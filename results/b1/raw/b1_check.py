#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os, platform, pynq
print("pynq version:", pynq.__version__)
print("BOARD:", os.environ.get("BOARD"))
print("python:", platform.python_version())
from pynq.overlays.base import BaseOverlay
base = BaseOverlay("base.bit")
print("base overlay loaded:", base.is_loaded())
print("LEDs:", len(base.leds), " buttons:", len(base.buttons))


# In[3]:


import time
for k in range(3):
    for led in base.leds: led.on()
    time.sleep(0.5)
    for led in base.leds: led.off()
    time.sleep(0.5)
print("hold BTN0 now...")
time.sleep(3)
print("buttons:", [b.read() for b in base.buttons])


# In[ ]:




