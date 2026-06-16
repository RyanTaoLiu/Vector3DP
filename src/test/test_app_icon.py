import os

from utils import globalVars


def test_app_icon_path_points_to_textless_logo():
    expected_path = os.path.join(
        globalVars.LOGOS_DIR,
        "dml-vector-3dp-app-icon.svg",
    )

    assert globalVars.APP_ICON_PATH == expected_path
    assert os.path.isfile(globalVars.APP_ICON_PATH)
