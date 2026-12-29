#!/usr/bin/env python3
"""Validate the selected research data. Use shasum on the transfer for full-file verification."""

from nor.cli import main
import sys

main(["inspect", *sys.argv[1:]])
