class NoOp:
    def __getattr__(self, name):
        return self

    def __call__(self, *args, **kwargs):
        return None

    def __bool__(self):
        return False  # 可选：使其在布尔上下文中为 False

    def __str__(self):
        return "NoOp"

    def __repr__(self):
        return "NoOp"