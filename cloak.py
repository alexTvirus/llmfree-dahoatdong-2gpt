from cloakbrowser import launch
from cloakbrowser import launch_persistent_context

PROFILE_DIR = "/home/seluser/.config/g4f-cdp"

# Pass a key explicitly (free via `cloakbrowser login`, or paid); otherwise the env var or saved key is used
browser = launch_persistent_context(
    PROFILE_DIR,
    humanize=True, 
human_preset="careful",
headless=False,
license_key="cb_b9935ce2a9bd4d4a8c3dbf849ff9ff19",
args=["--remote-debugging-port=58421"  ])

input("Nhấn Enter để đóng trình duyệt...") 
