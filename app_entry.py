"""Entry point of the frozen build (Tagid.exe, windowed).

    Tagid.exe [--delay N]   supervisor (launcher.py): starts itself with --main, restarts on crash
    Tagid.exe --main        the app: tray + overlay + ASR (main.py)
The keyboard hook runs in TagidHotkey.exe (console build of hotkey_proc.py, started hidden).
"""
import sys

if __name__ == "__main__":
    if "--main" in sys.argv:
        sys.argv.remove("--main")
        import main
        sys.exit(main.main())
    import launcher
    launcher.main()
