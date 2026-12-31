"""Store only the named simulator bot key in the current user's macOS Keychain."""

import ctypes as ct
from functools import cache

SERVICE = b"qualifier.muniquant.org.chall3_bot"


@cache
def security():
    sec = ct.CDLL("/System/Library/Frameworks/Security.framework/Security")
    fields = [ct.c_void_p, ct.c_uint32, ct.c_char_p, ct.c_uint32, ct.c_char_p]
    sec.SecKeychainFindGenericPassword.argtypes = fields + [
        ct.POINTER(ct.c_uint32),
        ct.POINTER(ct.c_void_p),
        ct.c_void_p,
    ]
    sec.SecKeychainAddGenericPassword.argtypes = fields + [ct.c_uint32, ct.c_char_p, ct.c_void_p]
    sec.SecKeychainItemFreeContent.argtypes = [ct.c_void_p, ct.c_void_p]
    return sec


def fields(name):
    account = name.encode()
    return (None, len(SERVICE), SERVICE, len(account), account)


def retrieve(name):
    sec = security()
    size = ct.c_uint32()
    data = ct.c_void_p()
    status = sec.SecKeychainFindGenericPassword(*fields(name), ct.byref(size), ct.byref(data), None)
    if status == -25300:
        return None
    if status:
        raise RuntimeError(f"Keychain lookup failed ({status})")
    try:
        return ct.string_at(data, size.value).decode()
    finally:
        sec.SecKeychainItemFreeContent(None, data)


def save(name, key):
    raw = key.encode()
    status = security().SecKeychainAddGenericPassword(*fields(name), len(raw), raw, None)
    if status or retrieve(name) != key:
        raise RuntimeError(f"Cannot verify Keychain entry ({status})")
