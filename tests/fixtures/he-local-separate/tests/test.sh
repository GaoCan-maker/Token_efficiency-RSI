#!/bin/bash
if test ! -e /tmp/he-ready && grep -q HE_OK /logs/artifacts/marker; then echo 1; else echo 0; fi > /logs/verifier/reward.txt
