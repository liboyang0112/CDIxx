#!/usr/bin/env python3
"""Install compile_commands.json with repo-root-relative paths.

CMake writes absolute paths into <build>/compile_commands.json; those break
vim/clangd parsing when the repo is accessed from another machine/path (sshfs,
remote clone). This rewrites every repo path relative to the repo root and
installs the result as a real file at the repo root (replacing the symlink),
which is where clangd searches. The build-dir copy is left untouched (absolute,
for local tooling). clangd requires an absolute "directory" to match entries
with relative "file" paths; it chdirs there, so -Iinclude resolves. If that
path does not exist on the current machine (remote clone), clangd falls back
to its own cwd -- launch vim from the repo root.

Usage: rel_compile_commands.py <in_json> <repo_root> <build_dir> <out_json>
"""
import json
import os
import re
import sys


def to_rel(path, root):
    # absolute repo path -> repo-root-relative; anything else untouched
    if path.startswith(root + os.sep):
        return path[len(root) + 1:]
    return path


def main():
    if len(sys.argv) != 5:
        print("Usage: rel_compile_commands.py <in_json> <repo_root> <build_dir> <out_json>", file=sys.stderr)
        sys.exit(1)
    src, root, build, dst = sys.argv[1:5]
    root = os.path.normpath(root)
    build_rel = os.path.relpath(os.path.normpath(build), root)

    with open(src) as f:
        data = json.load(f)

    for e in data:
        e["directory"] = root
        if "file" in e:
            e["file"] = to_rel(e["file"], root)
        if "output" in e:
            e["output"] = to_rel(e["output"], root)
        if "command" in e:
            cmd = e["command"]
            if build_rel != ".":
                cmd = cmd.replace(build + "/", build_rel + "/")
                cmd = cmd.replace(build + " ", build_rel + " ")
                # CMake emits -o relative to the build dir; rebase under build_rel
                cmd = re.sub(r"(?<=-o )CMakeFiles/", build_rel + "/CMakeFiles/", cmd)
            cmd = cmd.replace(root + "/", "")
            e["command"] = cmd
        if "arguments" in e:
            args = []
            for a in e["arguments"]:
                if build_rel != "." and a.startswith(build + "/"):
                    a = build_rel + "/" + a[len(build) + 1:]
                elif a.startswith(root + "/"):
                    a = a[len(root) + 1:]
                args.append(a)
            e["arguments"] = args

    out = json.dumps(data, indent=2) + "\n"
    if not os.path.islink(dst) and os.path.exists(dst):
        with open(dst) as f:
            if f.read() == out:
                return  # already installed and up to date
    if os.path.islink(dst):
        os.remove(dst)
    with open(dst, "w") as f:
        f.write(out)
    print(f"OK: installed relative compile_commands.json at {dst}")


if __name__ == "__main__":
    main()