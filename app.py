"""Root ModelScope Studio / Docker entrypoint for the CardioExposome WebApp."""

import os
from webapp.app import app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", os.environ.get("CARDIOEXPOSOME_PORT", "7860")))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
