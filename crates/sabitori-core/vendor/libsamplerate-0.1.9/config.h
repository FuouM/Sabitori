/* Sabitori: the configure-time settings libsamplerate 0.1.9 reads, for the
** float paths UVR's python-samplerate 0.1.0 uses (src_simple). The CPU_CLIPS
** and lrint settings only affect the short/int conversion helpers. */
#ifndef SABITORI_LIBSAMPLERATE_CONFIG_H
#define SABITORI_LIBSAMPLERATE_CONFIG_H

#define PACKAGE "libsamplerate"
#define VERSION "0.1.9"

#define HAVE_STDINT_H 1
#define HAVE_LRINT 1
#define HAVE_LRINTF 1

#define CPU_CLIPS_POSITIVE 0
#define CPU_CLIPS_NEGATIVE 0

#endif
