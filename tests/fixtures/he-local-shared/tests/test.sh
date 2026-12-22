#!/bin/bash
if grep -q HE_OK /tmp/he-ready; then echo 1; else echo 0; fi > /logs/verifier/reward.txt
