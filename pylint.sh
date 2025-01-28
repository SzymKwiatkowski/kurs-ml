#!/bin/bash

pylint $(git ls-files '*.py') --rcfile .pylintrc
