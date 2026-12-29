"""Yield this worker when a different GPU job arrives. Never signal other processes."""
import os,subprocess,time,threading
from pathlib import Path


def available(gpu):
    if os.getenv('SHARE43')=='1':
        free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
        return free>=int(os.getenv('MIN_FREE43','8192'))
    pids=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True)
    for pid in pids.split():
        try:
            args=Path('/proc',pid,'cmdline').read_bytes().split(b'\0')
        except FileNotFoundError:
            continue
        except PermissionError:
            return False
        if not any(q.endswith((b'/scripts/s43_train.py',b'/scripts/s43_roll.py',b'/scripts/s43_predict.py')) for q in args):
            return False
    return True


def guard():
    def check():
        while True:
            time.sleep(5)
            if not available(os.environ['GPU']):
                print('Yielding this Stage 4-3 worker to another GPU job',flush=True)
                os._exit(75)
    threading.Thread(target=check,daemon=True).start()


if __name__=='__main__':
    import sys
    sys.exit(0 if available(sys.argv[1]) else 1)
