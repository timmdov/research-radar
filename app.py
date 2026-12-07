"""Hugging Face Spaces entrypoint for the AI Research Trend Radar dashboard.

HF Spaces (Streamlit SDK) runs ``streamlit run app.py`` from the repo root. The
application package lives under ``src/research_radar``; this shim makes that
importable without an editable install, then delegates to the dashboard's ``main``.

On a Space the writable location is the app's working directory, so the SQLite
database and model cache default under ``./data`` and ``./.cache`` here too. Set
``GEMINI_API_KEY`` as a Space secret to enable the weekly digest; everything else
runs without it.
"""

import sys
from pathlib import Path

# Ensure the src-layout package is importable when run as a plain script.
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from research_radar.dashboard.app import main  # noqa: E402

if __name__ == "__main__":
    main()
else:
    # Streamlit executes the file as a module, not under __main__.
    main()
