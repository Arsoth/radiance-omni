/* sys/socket.h -- Win32 Winsock2 socket shim (strictly #ifdef _WIN32). */
#pragma once
#ifdef _WIN32

#include <winsock2.h>
#include <ws2tcpip.h>
#undef near
#undef far

#ifndef SHUT_RD
#define SHUT_RD   SD_RECEIVE
#define SHUT_WR   SD_SEND
#define SHUT_RDWR SD_BOTH
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#ifndef SOCK_CLOEXEC
#define SOCK_CLOEXEC 0
#endif

#endif /* _WIN32 */
