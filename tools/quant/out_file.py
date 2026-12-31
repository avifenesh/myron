"""The --out file of the tools in this folder. A tool that is copied to another machine needs this file beside it."""
import argparse
import json
import os


def out_file(text):
    """The argparse type of --out: a path that cannot be a file is refused before the run, not after it."""
    if os.path.isdir(text):
        raise argparse.ArgumentTypeError(f"{text} is a directory")
    if not text or not os.path.isdir(os.path.dirname(text) or "."):
        raise argparse.ArgumentTypeError(f"the directory of {text!r} does not exist")
    return text


def save(report, path, finished=True, indent=1):
    """Write the report as JSON and return the file's name. Nothing is written when path is None.

    An unfinished report goes to PATH.partial and the finished one to PATH, so a run that fails leaves the report of an
    earlier run as it was. Each file is replaced in one step.
    """
    text = json.dumps(report, indent=indent) + "\n"
    if path is None:
        return None
    if path.startswith(("/dev/fd/", "/dev/std")) or os.path.exists(path) and not os.path.isfile(path):  # >(command), a pipe
        if finished:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return path
    path = os.path.realpath(path)  # a symbolic link stays one
    target = path if finished else path + ".partial"
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(path + ".tmp", target)
    if finished and os.path.exists(path + ".partial"):
        os.remove(path + ".partial")
    return target
