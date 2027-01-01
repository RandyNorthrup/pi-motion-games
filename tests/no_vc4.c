// no_vc4.c: Mesa's driver of the Raspberry Pi 3 (vc4) on a PC, without its chip. Preloaded in front of a program, it answers the
// driver what the kernel of a Pi would answer. The driver then compiles every shader for the chip as it does there, with the same
// limits; what is drawn goes nowhere, so pictures stay empty. Needs a Linux whose Mesa has vc4 and a render node of any kind.
//   tests/test_chip.py builds and uses it. It comes from Ramp & Ruin.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <drm.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <vc4_drm.h>

enum { MOST = 1 << 16 };
static int memory[MOST], count; // a file in memory for every buffer, its number is the handle
static unsigned long long made;

static int ours(int fd) {
    struct stat s;
    return fd >= 0 && !fstat(fd, &s) && S_ISCHR(s.st_mode) && major(s.st_rdev) == 226;
}
static unsigned new_buffer(unsigned long long size) {
    for (int k = 1; k < MOST; k++) {
        const int h = 1 + (count++ % (MOST - 1));
        if (memory[h]) continue;
        const int f = memfd_create("vc4", MFD_CLOEXEC);
        if (f < 0 || ftruncate(f, (off_t)size)) return 0;
        memory[h] = f;
        return (unsigned)h;
    }
    return 0;
}

static int answer(int fd, unsigned long what, void *data) {
    (void)fd;
    switch (_IOC_NR(what)) {
    case _IOC_NR(DRM_IOCTL_VERSION): {
        struct drm_version *v = data;
        static const char name[] = "vc4";
        if (v->name && v->name_len) memcpy(v->name, name, v->name_len < 3 ? v->name_len : 3);
        v->name_len = 3, v->date_len = v->desc_len = 0, v->version_major = 0, v->version_minor = 1, v->version_patchlevel = 0;
        return 0;
    }
    case _IOC_NR(DRM_IOCTL_GET_CAP): ((struct drm_get_cap *)data)->value = 0; return 0;
    case _IOC_NR(DRM_IOCTL_SET_CLIENT_CAP): return 0;
    case _IOC_NR(DRM_IOCTL_GEM_CLOSE): {
        const unsigned h = ((struct drm_gem_close *)data)->handle;
        if (h < MOST && memory[h]) close(memory[h]), memory[h] = 0;
        return 0;
    }
    case DRM_COMMAND_BASE + DRM_VC4_GET_PARAM: {
        struct drm_vc4_get_param *p = data;
        switch (p->param) { // of the chip in a Raspberry Pi 3
        case DRM_VC4_PARAM_V3D_IDENT0: p->value = 0x02443356; break;
        case DRM_VC4_PARAM_V3D_IDENT1: p->value = 0x00431301; break;
        case DRM_VC4_PARAM_V3D_IDENT2: p->value = 0x00000000; break;
        default: p->value = 1; // loops and branches, ETC1, two threads, order of tiles, madvise, counters: the kernel has them all
        }
        return 0;
    }
    case DRM_COMMAND_BASE + DRM_VC4_CREATE_BO: {
        struct drm_vc4_create_bo *c = data;
        return (c->handle = new_buffer(c->size)) ? 0 : (errno = ENOMEM, -1);
    }
    case DRM_COMMAND_BASE + DRM_VC4_CREATE_SHADER_BO: {
        struct drm_vc4_create_shader_bo *c = data;
        return (c->handle = new_buffer(c->size)) ? 0 : (errno = ENOMEM, -1);
    }
    case DRM_COMMAND_BASE + DRM_VC4_MMAP_BO: {
        struct drm_vc4_mmap_bo *m = data;
        m->offset = (unsigned long long)m->handle << 32;
        return 0;
    }
    case DRM_COMMAND_BASE + DRM_VC4_SUBMIT_CL:
        if (getenv("NO_VC4_REFUSES")) return errno = EINVAL, -1; // like a kernel that does not want to draw this
        ((struct drm_vc4_submit_cl *)data)->seqno = ++made;
        return 0;
    case DRM_COMMAND_BASE + DRM_VC4_GEM_MADVISE: ((struct drm_vc4_gem_madvise *)data)->retained = 1; return 0;
    case DRM_COMMAND_BASE + DRM_VC4_WAIT_SEQNO:
    case DRM_COMMAND_BASE + DRM_VC4_WAIT_BO:
    case DRM_COMMAND_BASE + DRM_VC4_SET_TILING:
    case DRM_COMMAND_BASE + DRM_VC4_GET_TILING:
    case DRM_COMMAND_BASE + DRM_VC4_LABEL_BO: return 0;
    }
    errno = EINVAL;
    return -1;
}

int ioctl(int fd, unsigned long what, ...) {
    static int (*real)(int, unsigned long, ...);
    va_list a;
    va_start(a, what);
    void *data = va_arg(a, void *);
    va_end(a);
    if (!real) real = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
    return _IOC_TYPE(what) == DRM_IOCTL_BASE && ours(fd) ? answer(fd, what, data) : real(fd, what, data);
}

static void *map(void *at, size_t n, int allowed, int flags, int fd, long long from, const char *name) {
    void *(*real)(void *, size_t, int, int, int, off_t) = (void *(*)(void *, size_t, int, int, int, off_t))dlsym(RTLD_NEXT, name);
    if (fd >= 0 && !(flags & MAP_ANONYMOUS) && from >> 32 > 0 && from >> 32 < MOST && memory[from >> 32] && ours(fd)) return real(at, n, allowed, flags, memory[from >> 32], 0);
    return real(at, n, allowed, flags, fd, from);
}
void *mmap(void *at, size_t n, int allowed, int flags, int fd, off_t from) { return map(at, n, allowed, flags, fd, from, "mmap"); }
void *mmap64(void *at, size_t n, int allowed, int flags, int fd, off_t from) { return map(at, n, allowed, flags, fd, from, "mmap64"); }
