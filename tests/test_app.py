"""Open both dashboard pages without a browser and check they show no errors."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_sales_page():
    app = AppTest.from_file(APP, default_timeout=90).run()
    assert not app.exception
    assert app.metric[0].value == "£19.10M"
    app.selectbox[0].select("France").run()
    assert not app.exception and app.metric[0].value == "£296k"


