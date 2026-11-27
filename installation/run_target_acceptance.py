"""Preserve the acceptance suite while cleaning its worker on interruption."""
import signal
import run_acceptance as suite

BaseTree = suite.ProcessTree


class CleanupTree(BaseTree):
    def __exit__(self, kind, value, traceback):
        try:
            if kind is not None:
                self.stop()
        finally:
            super().__exit__(kind, value, traceback)


def interrupted(signum, frame):
    raise KeyboardInterrupt('Acceptance supervisor interrupted')


def main():
    signal.signal(signal.SIGTERM, interrupted)
    suite.ProcessTree = CleanupTree
    return suite.main()


if __name__ == '__main__':
    raise SystemExit(main())
