"""Download the best checkpoint of an AutoScientist run (a LoRA adapter, .tgz) with the Adaption SDK.
The API key is read from the app's .env into this process only.
Usage: python download_adapter.py /path/to/brainprofile RUN_ID OUT.tgz"""
import sys
APP, RUN, OUT = sys.argv[1:4]
sys.path.insert(0, APP)
import server  # noqa: E402,F401  (loads ADAPTION_API_KEY from the app's .env)
from adaption import Adaption  # noqa: E402

client = Adaption()
run = client.autoscientist.get(RUN)
print("status", run.status, "| best win rate", run.best_win_rate, "| download available", run.download_available)
with client.autoscientist.with_streaming_response.download(run.id, timeout=1800) as r:
    r.stream_to_file(OUT)
print("saved", OUT)
