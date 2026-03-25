/*
 * realtime.hpp
 *
 * Python binding for Rubber Band real-time stretcher (Rubber Band 4.0 API)
 */

#ifndef REALTIME_HPP_
#define REALTIME_HPP_

#include <rubberband/RubberBandStretcher.h>
#include <Python.h>
#include <vector>

namespace RubberBand {
class RubberBandStretcher;
}

/**
 * RealTimeStretcher - Python type wrapping RubberBandStretcher in real-time mode.
 * Uses float32 mono or multi-channel (de-interleaved) audio.
 */
struct RealTimeStretcherObject {
    PyObject_HEAD
    RubberBand::RubberBandStretcher* stretcher;
};

extern PyTypeObject RealTimeStretcherType;

/* Create and initialize a RealTimeStretcher (called from module init) */
int RealTimeStretcher_Init();

#endif /* REALTIME_HPP_ */
