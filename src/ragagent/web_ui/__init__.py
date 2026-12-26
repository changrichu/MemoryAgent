"""Web UI(懒加载,需 ui extra 的 streamlit)"""


def __getattr__(name):
    if name == "build_app":
        from .streamlit_app import build_app

        return build_app
    raise AttributeError(name)


__all__ = ["build_app"]
