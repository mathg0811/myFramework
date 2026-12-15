# 2026-12-16 — Docker Desktop does not start after an unclean shutdown

**Where**: reference laptop, Docker Desktop 4.45.0 (WSL2 backend), while setting up the training image (#106).

## Symptom
After the laptop restarted unexpectedly, Docker Desktop showed an error dialog offering only *Quit* and *Reset to
factory defaults*; `docker version` could not reach `dockerDesktopLinuxEngine` and the `docker-desktop` WSL distro
stayed stopped. The backend log (`%LOCALAPPDATA%\Docker\log\host\com.docker.backend.exe.log`) ended with
`initializing Inference manager: listening on unix://…\AppData\Local\Docker\run\dockerInference: remove …`.

## Root cause
The backend's Unix-domain socket file `%LOCALAPPDATA%\Docker\run\dockerInference` survived the unclean shutdown.
On start the backend tries to remove it and fails: Windows reports the AF_UNIX reparse point as inaccessible
(error 1920), so neither the backend nor `del` / `fsutil reparsepoint delete` can remove it.

## Fix
Quit Docker Desktop, rename the folder aside (`Rename-Item "$env:LOCALAPPDATA\Docker\run" run.stale-<date>`), and
start Docker Desktop again; it creates a fresh `run` folder. Images and volumes are untouched. The stale folder can
be deleted after the next reboot.

## Prevention
- Never choose *Reset to factory defaults* for this error: it deletes all images and volumes (the training image is
  ~10 GB to rebuild).
- Linked from `docs/ENVIRONMENT.md` §3.1.
