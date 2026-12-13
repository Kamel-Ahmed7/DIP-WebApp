import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app import app as flask_app

flask_app.template_folder = os.path.join(ROOT_DIR, "templates")
flask_app.static_folder = os.path.join(ROOT_DIR, "static")


def app(environ, start_response):
    path = environ.get("PATH_INFO", "")
    # لو Vercel بعت المسار مسبوق بـ /api/index أو /api/index.py نشيله عشان Flask يلاقي / و /process
    for prefix in ("/api/index.py", "/api/index"):
        if path.startswith(prefix):
            environ["PATH_INFO"] = path[len(prefix):] or "/"
            break
    return flask_app(environ, start_response)
