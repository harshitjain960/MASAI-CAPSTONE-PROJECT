import os
from streamlit.testing.v1 import AppTest

# Dynamically resolve app.py in the root directory relative to this test file
APP = os.path.join(os.path.dirname(__file__), "..", "app.py")

def ask(at, question):
    at.text_input(key="question").set_value(question).run()
    at.button(key="ask").click().run()

def test_app_flow():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    
    ask(at, "What is the early closure fee on a two year contract?")
    # Index [0] gets the first element from the at.success ElementList
    assert len(at.success) == 1 and "1,500" in at.success[0].value
