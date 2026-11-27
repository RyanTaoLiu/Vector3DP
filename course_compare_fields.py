"""Open the local saved-field comparison; Ctrl+C stops the local service."""
import time
import webbrowser
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

def main():
    from native_runtime import restart_if_needed
    restart=restart_if_needed(Path(__file__))
    if restart is not None:return restart
    from course_reporting.field_comparison_server import FieldComparisonServer
    service=FieldComparisonServer()
    print('Local field comparison: '+service.url,flush=True)
    webbrowser.open(service.url)
    try:
        while True:time.sleep(.5)
    except KeyboardInterrupt:pass
    finally:service.close()
    return 0
if __name__=='__main__':raise SystemExit(main())
