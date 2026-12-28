/* netinet/in.h -- Win32 Winsock2 inet shim (strictly #ifdef _WIN32). */
#pragma once
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#undef near
#undef far
#endif /* _WIN32 */
