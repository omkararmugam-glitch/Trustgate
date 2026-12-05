"""``python -m trustgate <command>``: the same CLI as the ``trustgate`` console script.

Prefer this form on Windows: it needs no ``trustgate.exe`` launcher (which Application Control
policies may block) and always uses the interpreter you call. Examples::

    python -m trustgate --help
    python -m trustgate status
    python -m trustgate --mock pipeline
"""

from trustgate.cli import main

if __name__ == "__main__":
    main()
