"""本地 JSON HTTP 服务，单一工作线程拥有 GPU 引擎。"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from engine import load_engine


class Service:
    def __init__(self, engine):
        self.engine = engine
        self.condition = threading.Condition()
        self.requests = {}
        self.stopping = False
        self.completed = 0
        self.failed = 0
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    def work(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopping or self.engine.waiting or self.engine.active)
                if self.stopping:
                    self.engine.abort_all()
                    self.condition.notify_all()
                    return
                try:
                    self.engine.tick()
                except Exception:
                    self.failed += 1
                self.condition.notify_all()
            # 让 HTTP 线程有机会在迭代边界提交或取消请求。
            time.sleep(0.001)

    def close(self):
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        self.worker.join()


def handler(service):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, value):
            body = json.dumps(value,ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):
                pass

        def do_GET(self):
            with service.condition:
                if self.path == '/health':
                    return self.reply(200,dict(status='ready',model=service.engine.model.config.model_type))
                if self.path == '/metrics':
                    return self.reply(200,dict(waiting=len(service.engine.waiting),active=len(service.engine.active),
                                              completed=service.completed,failed=service.failed,
                                              peak_cache_bytes=service.engine.peak_cache_bytes))
                if self.path == '/requests':
                    return self.reply(200,{key: r.reason or 'pending' for key,r in service.requests.items()})
            self.reply(404,dict(error='未知路径'))

        def do_DELETE(self):
            key = self.path.removeprefix('/requests/')
            with service.condition:
                r = service.requests.get(key) if self.path.startswith('/requests/') else None
                if r is None:
                    return self.reply(404,dict(error='请求不存在'))
                r.cancelled = True
                service.condition.notify_all()
            self.reply(202,dict(id=key,status='cancellation_requested'))

        def do_POST(self):
            if self.path != '/generate':
                return self.reply(404,dict(error='未知路径'))
            r = None
            try:
                self.connection.settimeout(30)
                length = int(self.headers.get('Content-Length','0'))
                if not 0 < length <= 65536:
                    raise ValueError('请求体必须为1到65536字节')
                data = json.loads(self.rfile.read(length))
                if not isinstance(data,dict):
                    raise ValueError('请求体必须是 JSON 对象')
                ids = service.engine.encode(data.get('prompt'))
                with service.condition:
                    if service.stopping:
                        return self.reply(503,dict(error='服务关闭中'))
                    r = service.engine.submit(ids,data.get('max_new_tokens',32))
                    service.requests[r.id] = r
                    service.condition.notify_all()
                    ready = service.condition.wait_for(lambda: r.reason is not None,timeout=120)
                    if not ready:
                        r.cancelled = True
                        service.condition.notify_all()
                        return self.reply(504,dict(error='生成超时',id=r.id))
                    result = r.result()
                    result['text'] = service.engine.tokenizer.decode(r.tokens,skip_special_tokens=True)
                    service.completed += 1
                self.reply(500 if r.error else 200,result)
            except OverflowError as exc:
                self.reply(429,dict(error=str(exc)))
            except (ValueError,TypeError,TimeoutError) as exc:
                self.reply(400,dict(error=str(exc)))
            finally:
                if r is not None:
                    with service.condition:
                        service.requests.pop(r.id,None)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',default='models/Qwen2.5-0.5B-Instruct')
    parser.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    parser.add_argument('--dtype',default='float32',choices=['float32','float16'])
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--max-batch',type=int,default=4)
    args = parser.parse_args()
    service = Service(load_engine(args.model,args.device,args.dtype,max_batch=args.max_batch))
    server = ThreadingHTTPServer(('127.0.0.1',args.port),handler(service))
    server.daemon_threads = True
    print(f'Listening on http://127.0.0.1:{server.server_port}',flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()


if __name__ == '__main__':
    main()
