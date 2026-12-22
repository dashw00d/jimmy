#!/bin/sh
# Stands in for `plexa` in tests, which link to it from a temporary directory.
# Everything it knows sits beside that link:
#   <command>.out   printed to stdout        <command>.err   printed to stderr
#   <command>.code  exit code                <command>.sleep seconds to hang
# Calls are appended to calls.log and messages to sent.log. After a `send`,
# `<command>.after-send.out` wins over `<command>.out`.
dir=$(dirname "$0")
[ "$1" = "-C" ] && shift 2
printf '%s\n' "$*" >> "$dir/calls.log"
cmd=$1
case "$*" in
  "send --cancel"*) cmd=cancel ;;
  "answer "*" --json") [ $# -gt 3 ] && cmd=answered ;;
esac
[ -f "$dir/$cmd.sleep" ] && sleep "$(cat "$dir/$cmd.sleep")"
if [ "$cmd" = send ]; then
  { cat; echo; echo ---; } >> "$dir/sent.log"
fi
if [ -f "$dir/$cmd.after-send.out" ] && [ -f "$dir/sent.log" ]; then
  cat "$dir/$cmd.after-send.out"
elif [ -f "$dir/$cmd.out" ]; then
  cat "$dir/$cmd.out"
fi
if [ "$cmd" = events ]; then
  # Like the real stream: stays open, and reports a message once it was sent.
  i=0
  while [ $i -lt 100 ]; do
    if [ -f "$dir/sent.log" ] && [ -f "$dir/prompted.out" ]; then
      cat "$dir/prompted.out"
      exec sleep 5
    fi
    sleep 0.05
    i=$((i + 1))
  done
fi
[ -f "$dir/$cmd.err" ] && cat "$dir/$cmd.err" >&2
[ -f "$dir/$cmd.code" ] && exit "$(cat "$dir/$cmd.code")"
exit 0
