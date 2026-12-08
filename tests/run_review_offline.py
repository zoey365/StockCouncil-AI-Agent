"""Run the complete suite with credentials hidden and all external I/O blocked."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
real_urlopen=urllib.request.urlopen

def local_only(request,*args,**kwargs):
    url=request.full_url if hasattr(request,'full_url') else str(request)
    if urlsplit(url).hostname not in {'127.0.0.1','localhost'}:
        raise AssertionError('Offline tests blocked an external request')
    return real_urlopen(request,*args,**kwargs)

with patch('openai.OpenAI',side_effect=AssertionError('Offline tests blocked image model client')), \
     patch('streamlit.secrets',{}), \
     patch('llm.OpenAI',side_effect=AssertionError('Offline tests blocked a paid model client')), \
     patch('akshare.utils.http.request',side_effect=AssertionError('Offline tests blocked a data request')), \
     patch('requests.sessions.Session.request',side_effect=AssertionError('Offline tests blocked external HTTP')), \
     patch('urllib.request.urlopen',side_effect=local_only):
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_*.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(not result.wasSuccessful())
