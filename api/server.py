#!/usr/bin/env python3
import argparse
import array
import base64
import binascii
import ctypes as c
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import wave


RATE = 24000
MODEL = 'zipvoice-rknn'
MODES = ('fixed10', 'punctuation')
MAX_BODY = 16 * 1024 * 1024
CALLBACK = c.CFUNCTYPE(c.c_int, c.POINTER(c.c_float), c.c_size_t, c.c_int,
                       c.c_size_t, c.c_char_p, c.c_void_p)


class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code


def bad(message):
    return ApiError(400, 'invalid_request', message)


def string(value, name, limit, empty=False):
    if not isinstance(value, str) or '\0' in value or (not empty and not value.strip()):
        raise bad(f'{name} must be a valid string')
    try:
        size = len(value.encode('utf-8'))
    except UnicodeEncodeError:
        raise bad(f'{name} contains invalid Unicode') from None
    if size > limit:
        raise bad(f'{name} exceeds {limit} UTF-8 bytes')
    return value


def number(value, name, low, high):
    if type(value) not in (float, int) or not low <= value <= high:
        raise bad(f'{name} must be between {low} and {high}')
    return value


def pcm16(samples, length):
    scale = c.c_float

    def sample(value):
        value = min(1.0, max(-1.0, value))
        scaled = scale(value * (32768 if value < 0 else 32767)).value
        return int(scaled - 0.5 if scaled < 0 else scaled + 0.5)

    data = array.array('h', (sample(samples[i]) for i in range(length)))
    if sys.byteorder != 'little':
        data.byteswap()
    return data.tobytes()


class Engine:
    def __init__(self, library, manifest, voice, mode):
        config = json.loads(manifest.read_text(encoding='utf-8'))
        self.voices = [row['id'] for row in config['voices']]
        self.default_voice = voice or config['default_voice']
        self.default_mode = mode or config['default_mode']
        self.lock = threading.Lock()
        self.active = None
        if self.default_voice not in self.voices or self.default_mode not in MODES:
            raise ValueError('invalid startup voice or mode')
        self.lib = c.CDLL(str(library))
        handle, text, size = c.c_void_p, c.c_char_p, c.c_size_t
        signatures = {
            'zv_create': (handle, text, handle, size),
            'zv_configure': (c.c_int, handle, text, text),
            'zv_configure_reference': (c.c_int, handle, text, c.c_double, c.c_double, text, text),
            'zv_synthesize': (c.c_int, handle, text, c.c_float, c.c_uint64, CALLBACK, handle, handle, size),
            'zv_get_metrics': (size, handle, handle, size),
            'zv_last_error': (size, handle, handle, size),
            'zv_get_info': (size, handle, handle, size),
            'zv_destroy': (c.c_int, handle),
        }
        for name, (result, *arguments) in signatures.items():
            function = getattr(self.lib, name)
            function.restype = result
            function.argtypes = arguments
        error = c.create_string_buffer(4096)
        self.handle = self.lib.zv_create(os.fsencode(manifest), error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode('utf-8', 'replace'))
        self.active = ('preset', config['default_voice'], config['default_mode'])
        try:
            self.configure(self.default_voice, self.default_mode, None)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.lib.zv_destroy(self.handle)

    def read(self, function):
        getter = getattr(self.lib, function)
        size = getter(self.handle, None, 0)
        if not size:
            return ''
        buffer = c.create_string_buffer(size)
        getter(self.handle, buffer, size)
        return buffer.value.decode('utf-8', 'replace')

    def check(self, status):
        if status:
            message = self.read('zv_last_error') or 'SDK synthesis failed'
            if status == 1:
                raise bad(message)
            if status == 4:
                raise ApiError(429, 'engine_busy', message)
            logging.error('SDK status=%s %s', status, message)
            raise ApiError(500, 'sdk_error', 'RKNN SDK request failed. Check the service log.')

    def configure(self, voice, mode, reference):
        if reference is None:
            key = ('preset', voice, mode)
            if key != self.active:
                self.active = None
                self.check(self.lib.zv_configure(self.handle, voice.encode(), mode.encode()))
                self.active = key
            return
        audio, start, duration, transcript = reference
        key = ('reference', hashlib.sha256(audio).digest(), start, duration, transcript, mode)
        if key != self.active:
            self.active = None
            with tempfile.NamedTemporaryFile(suffix='.wav') as file:
                file.write(audio)
                file.flush()
                self.check(self.lib.zv_configure_reference(self.handle, os.fsencode(file.name),
                           start, duration, transcript.encode(), mode.encode()))
            self.active = key

    def synthesize(self, text, speed, seed, send):
        failure = None

        @CALLBACK
        def emit(samples, count, rate, index, segment, user):
            nonlocal failure
            try:
                if rate != RATE:
                    raise RuntimeError(f'Unexpected SDK sample rate {rate}')
                send(pcm16(samples, count))
            except Exception as exc:
                failure = exc
                return 0
            return 1

        status = self.lib.zv_synthesize(self.handle, text.encode(), speed, seed, emit, None, None, 0)
        if failure:
            raise failure
        self.check(status)
        return json.loads(self.read('zv_get_metrics'))


def reference_input(value):
    if not isinstance(value, dict) or set(value) - {'wav_base64', 'start_s', 'duration_s', 'transcript'}:
        raise bad('reference must contain wav_base64 and optional start_s, duration_s, transcript')
    try:
        audio = base64.b64decode(string(value.get('wav_base64'), 'wav_base64', MAX_BODY), validate=True)
    except (ValueError, binascii.Error):
        raise bad('reference.wav_base64 must be standard base64') from None
    if len(audio) < 12 or audio[:4] != b'RIFF' or audio[8:12] != b'WAVE':
        raise bad('reference must be a WAV file')
    start = number(value.get('start_s', 0), 'start_s', 0, 3600)
    duration = number(value.get('duration_s', 0), 'duration_s', 0, 5)
    if 0 < duration < 2:
        raise bad('duration_s must be 0 or between 2 and 5')
    transcript = string(value.get('transcript', ''), 'transcript', 4096, empty=True)
    return audio, start, duration, transcript


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 30
    server_version = 'ZipVoiceAPI/1'

    def headers_for(self, status, media_type, length=None, extra=None):
        self.close_connection = True
        self.send_response(status)
        self.send_header('Connection', 'close')
        self.send_header('Content-Type', media_type)
        if length is not None:
            self.send_header('Content-Length', str(length))
        for key, value in (extra or {}).items():
            self.send_header(key, str(value))
        self.end_headers()

    def reply(self, status, payload, media_type='application/json; charset=utf-8', extra=None):
        if isinstance(payload, dict):
            payload = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.headers_for(status, media_type, len(payload), extra)
        self.wfile.write(payload)

    def dispatch(self, method):
        self.streaming = False
        try:
            token = self.server.token
            authorized = not token or hmac.compare_digest(
                self.headers.get('Authorization', '').encode('latin-1'), b'Bearer ' + token)
            if not authorized:
                raise ApiError(401, 'unauthorized', 'A valid bearer token is required')
            route = self.path.split('?', 1)[0]
            if method == 'GET' and route == '/healthz':
                self.reply(200, {'status': 'ready', 'model': MODEL})
            elif method == 'GET' and route == '/v1/voices':
                engine = self.server.engine
                self.reply(200, dict(voices=engine.voices, default_voice=engine.default_voice,
                                     default_mode=engine.default_mode, sample_rate=RATE))
            elif method == 'POST' and route == '/v1/audio/speech':
                if not self.server.engine.lock.acquire(blocking=False):
                    raise ApiError(429, 'engine_busy', 'An active request is using the RKNN engine')
                try:
                    self.speech(self.read_json())
                finally:
                    self.server.engine.lock.release()
            else:
                raise ApiError(404, 'not_found', 'Unknown API route')
        except OSError:
            self.close_connection = True
        except Exception as exc:
            if not isinstance(exc, ApiError):
                logging.exception('Unhandled API error')
                exc = ApiError(500, 'server_error', 'Synthesis could not be completed')
            if not self.streaming:
                try:
                    extra = {'Retry-After': '1'} if exc.status == 429 else None
                    self.reply(exc.status, {'error': {'code': exc.code, 'message': str(exc)}}, extra=extra)
                except OSError:
                    pass

    def do_GET(self):
        self.dispatch('GET')

    def do_POST(self):
        self.dispatch('POST')

    def read_json(self):
        if self.headers.get_content_type() != 'application/json':
            raise ApiError(415, 'unsupported_content_type', 'Send application/json')
        lengths = self.headers.get_all('Content-Length', [])
        if self.headers.get('Transfer-Encoding') or len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
            raise bad('A single Content-Length is required')
        if len(lengths[0]) > 8 or int(lengths[0]) > MAX_BODY:
            raise ApiError(413, 'request_too_large', 'Request body exceeds 16 MiB')
        length = int(lengths[0])
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise bad('Request body is incomplete')
        try:
            data = json.loads(raw.decode('utf-8'))
        except (ValueError, RecursionError):
            raise bad('Request body must be a UTF-8 JSON object') from None
        if not isinstance(data, dict):
            raise bad('Request body must be a JSON object')
        return data

    def speech(self, data):
        fields = {'model', 'input', 'voice', 'mode', 'speed', 'seed', 'response_format', 'stream', 'reference'}
        if set(data) - fields or data.get('model', MODEL) != MODEL:
            raise bad('Request contains an unknown field or model')
        text = string(data.get('input'), 'input', 65536)
        response_format = data.get('response_format', 'wav')
        stream = data.get('stream', False)
        if response_format not in ('wav', 'pcm') or type(stream) is not bool:
            raise bad('response_format must be wav or pcm and stream must be a boolean')
        if stream and response_format != 'pcm':
            raise bad('Streaming requires response_format pcm')
        speed = number(data.get('speed', 1), 'speed', 0.5, 2)
        seed = data.get('seed', 666)
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise bad('seed must be an unsigned 64-bit integer')
        engine = self.server.engine
        voice = data.get('voice', engine.default_voice)
        mode = data.get('mode', engine.default_mode)
        if voice not in engine.voices or mode not in MODES:
            raise bad('Unknown voice or mode')
        reference = None
        if 'reference' in data:
            if 'voice' in data:
                raise bad('Choose either voice or reference')
            reference = reference_input(data['reference'])
        engine.configure(voice, mode, reference)
        headers = {'X-Audio-Sample-Rate': RATE, 'X-Audio-Channels': 1, 'X-Audio-Format': 's16le'}
        media_type = 'audio/wav' if response_format == 'wav' else 'application/octet-stream'
        output = io.BytesIO()

        def chunk(pcm):
            if not pcm:
                return
            if not self.streaming:
                self.streaming = True
                self.headers_for(200, media_type, extra={**headers, 'Transfer-Encoding': 'chunked'})
            self.wfile.write(f'{len(pcm):x}\r\n'.encode('ascii'))
            self.wfile.write(pcm)
            self.wfile.write(b'\r\n')
            self.wfile.flush()

        metrics = engine.synthesize(text, speed, seed, chunk if stream else output.write)
        if stream:
            if not self.streaming:
                raise ApiError(500, 'empty_audio', 'SDK returned no audio')
            self.wfile.write(b'0\r\n\r\n')
            return
        pcm = output.getvalue()
        if response_format == 'wav':
            output = io.BytesIO()
            with wave.open(output, 'wb') as wav:
                wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                wav.writeframes(pcm)
            pcm = output.getvalue()
        headers.update({'X-Audio-RTF': f'{metrics["rtf"]:.6f}', 'X-Audio-TTFT-Ms': f'{metrics["ttft_ms"]:.3f}'})
        self.reply(200, pcm, media_type, headers)


class Server(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 16


def main():
    parser = argparse.ArgumentParser(description='Serve the ZipVoice RKNN C SDK over HTTP')
    parser.add_argument('--host', default=os.getenv('ZIPVOICE_HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=os.getenv('ZIPVOICE_PORT', '8787'))
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--sdk-library', type=Path, default=os.getenv('ZIPVOICE_SDK_LIBRARY'))
    parser.add_argument('--voice', default=os.getenv('ZIPVOICE_VOICE'))
    parser.add_argument('--mode', choices=MODES, default=os.getenv('ZIPVOICE_MODE'))
    args = parser.parse_args()
    token = os.getenv('ZIPVOICE_API_KEY', '').encode('utf-8')
    if args.host not in ('127.0.0.1', 'localhost') and not token:
        parser.error('ZIPVOICE_API_KEY is required when listening beyond loopback')
    if not 1 <= args.port <= 65535:
        parser.error('port must be between 1 and 65535')
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    root = Path(__file__).resolve().parent.parent
    manifest = args.manifest or root / 'config/manifest.dynamic.punctuation.json'
    library = args.sdk_library or root / 'dynamic/lib/libzipvoice_rknn.so'

    def stop(signum, frame):
        raise KeyboardInterrupt

    with Server((args.host, args.port), Handler) as server:
        server.engine = Engine(library.resolve(strict=True), manifest.resolve(strict=True), args.voice, args.mode)
        server.token = token
        signal.signal(signal.SIGTERM, stop)
        logging.info('Ready at http://%s:%s', args.host, args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.engine.close()


if __name__ == '__main__':
    main()
