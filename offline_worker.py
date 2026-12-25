"""Local worker entry point. Reject network operations via Python sockets."""
import os,sys,runpy
from pathlib import Path
def offline(event,args):
    if event in {'socket.connect','socket.getaddrinfo','socket.gethostbyname','socket.sendto','socket.sendmsg','socket.bind'}:
        raise PermissionError('Network disabled in voice worker')
sys.addaudithook(offline)
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1',DO_NOT_TRACK='1',GRADIO_ANALYTICS_ENABLED='False',TOKENIZERS_PARALLELISM='false')
if __name__=='__main__':
    if sys.argv[1:]==['--test']:
        import socket
        try: socket.getaddrinfo('localhost',80)
        except PermissionError: print('Offline guard passed')
        else: raise RuntimeError('Offline guard failed')
    else:
        root=Path(__file__).resolve().parent
        sys.path.insert(0,str(root))
        runpy.run_path(str(root/'worker.py'),run_name='__main__')
