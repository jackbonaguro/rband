/*
 * realtime.cpp
 *
 * Python binding for Rubber Band real-time stretcher (Rubber Band 4.0 API)
 */

#define PY_SSIZE_T_CLEAN
#define PY_ARRAY_UNIQUE_SYMBOL rubberband_ARRAY_API
#define NO_IMPORT_ARRAY
#include <Python.h>
#include <structmember.h>
#include <arrayobject.h>
#include <rubberband/RubberBandStretcher.h>
#include <vector>
#include <stdexcept>
#include <cstring>

#include "realtime.hpp"

using RubberBand::RubberBandStretcher;
using RB = RubberBandStretcher;

/* --- Helper: get float32 buffer from numpy array or sequence --- */
static int getFloatBuffer(PyObject* obj, float** out_ptr, Py_ssize_t* out_len) {
    if (PyArray_Check(obj)) {
        PyArrayObject* arr = (PyArrayObject*)obj;
        if (PyArray_NDIM(arr) != 1) {
            PyErr_SetString(PyExc_ValueError, "Array must be 1-dimensional");
            return -1;
        }
        if (PyArray_TYPE(arr) != NPY_FLOAT32) {
            PyErr_SetString(PyExc_ValueError, "Array must be float32 (dtype='float32')");
            return -1;
        }
        if (!PyArray_IS_C_CONTIGUOUS(arr)) {
            PyErr_SetString(PyExc_ValueError, "Array must be C-contiguous");
            return -1;
        }
        *out_ptr = (float*)PyArray_DATA(arr);
        *out_len = PyArray_SIZE(arr);
        return 0;
    }
    /* Fallback: try to convert from sequence to temporary buffer */
    PyErr_SetString(PyExc_TypeError, "Input must be a numpy float32 array");
    return -1;
}

/* --- Constructor --- */
static int RealTimeStretcher_init(RealTimeStretcherObject* self, PyObject* args, PyObject* kwargs) {
    static const char* kwlist[] = {
        "sample_rate", "channels", "options", "time_ratio", "pitch_scale", NULL
    };
    unsigned int sample_rate = 48000;
    unsigned int channels = 1;
    int options = (int)RB::OptionProcessRealTime;
    double time_ratio = 1.0;
    double pitch_scale = 1.0;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "II|idd", (char**)kwlist,
            &sample_rate, &channels, &options, &time_ratio, &pitch_scale)) {
        return -1;
    }

    if (channels < 1 || channels > 256) {
        PyErr_SetString(PyExc_ValueError, "channels must be between 1 and 256");
        return -1;
    }

    /* Force real-time mode */
    options |= (int)RB::OptionProcessRealTime;

    try {
        self->stretcher = new RubberBandStretcher(
            sample_rate, channels,
            (RB::Options)options,
            time_ratio, pitch_scale
        );
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return -1;
    }

    return 0;
}

/* --- Destructor --- */
static void RealTimeStretcher_dealloc(RealTimeStretcherObject* self) {
    delete self->stretcher;
    self->stretcher = nullptr;
    Py_TYPE(self)->tp_free((PyObject*)self);
}

/* --- process(input, final=False) --- */
static PyObject* RealTimeStretcher_process(RealTimeStretcherObject* self, PyObject* args, PyObject* kwargs) {
    static const char* kwlist[] = { "input", "final", NULL };
    PyObject* input_obj = NULL;
    int final_flag = 0;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|p", (char**)kwlist,
            &input_obj, &final_flag)) {
        return NULL;
    }

    float* data = NULL;
    Py_ssize_t n_frames = 0;

    if (getFloatBuffer(input_obj, &data, &n_frames) < 0) {
        return NULL;
    }

    size_t n_channels = self->stretcher->getChannelCount();

    /* Build channel pointer array (de-interleaved). For mono, one pointer. */
    if (n_channels == 1) {
        const float* ch[1] = { data };
        self->stretcher->process(ch, (size_t)n_frames, (bool)final_flag);
    } else {
        /* Multi-channel: assume interleaved input, de-interleave into temp buffers */
        std::vector<std::vector<float>> channel_bufs(n_channels);
        size_t frames = (size_t)n_frames;
        for (size_t c = 0; c < n_channels; c++) {
            channel_bufs[c].resize(frames);
        }
        for (size_t i = 0; i < frames; i++) {
            for (size_t c = 0; c < n_channels; c++) {
                channel_bufs[c][i] = data[i * n_channels + c];
            }
        }
        std::vector<const float*> ch_ptrs(n_channels);
        for (size_t c = 0; c < n_channels; c++) {
            ch_ptrs[c] = channel_bufs[c].data();
        }
        self->stretcher->process(ch_ptrs.data(), frames, (bool)final_flag);
    }

    Py_RETURN_NONE;
}

/* --- available() -> int --- */
static PyObject* RealTimeStretcher_available(RealTimeStretcherObject* self, PyObject* Py_UNUSED(ignored)) {
    int n = self->stretcher->available();
    return PyLong_FromLong(n);
}

/* --- retrieve(count) -> ndarray --- */
static PyObject* RealTimeStretcher_retrieve(RealTimeStretcherObject* self, PyObject* args) {
    Py_ssize_t count = 0;
    if (!PyArg_ParseTuple(args, "n", &count)) {
        return NULL;
    }
    if (count <= 0) {
        PyErr_SetString(PyExc_ValueError, "count must be positive");
        return NULL;
    }

    size_t n_channels = self->stretcher->getChannelCount();
    npy_intp dims[1] = { (npy_intp)(count * n_channels) };

    PyObject* arr = PyArray_EMPTY(1, dims, NPY_FLOAT32, 0);
    if (!arr) return NULL;

    float* out_data = (float*)PyArray_DATA((PyArrayObject*)arr);

    size_t retrieved = 0;
    if (n_channels == 1) {
        float* ch[1] = { out_data };
        retrieved = self->stretcher->retrieve(ch, (size_t)count);
    } else {
        std::vector<std::vector<float>> channel_bufs(n_channels);
        for (size_t c = 0; c < n_channels; c++) {
            channel_bufs[c].resize((size_t)count);
        }
        std::vector<float*> ch_ptrs(n_channels);
        for (size_t c = 0; c < n_channels; c++) {
            ch_ptrs[c] = channel_bufs[c].data();
        }
        retrieved = self->stretcher->retrieve(ch_ptrs.data(), (size_t)count);
        /* Interleave into output */
        for (size_t i = 0; i < retrieved; i++) {
            for (size_t c = 0; c < n_channels; c++) {
                out_data[i * n_channels + c] = channel_bufs[c][i];
            }
        }
    }

    if (retrieved < (size_t)count) {
        /* Resize array if we got fewer samples */
        npy_intp new_dims[1] = { (npy_intp)(retrieved * n_channels) };
        PyArray_Dims d = { new_dims, 1 };
        PyObject* resized = PyArray_Resize((PyArrayObject*)arr, &d, 0, NPY_CORDER);
        if (!resized) {
            Py_DECREF(arr);
            return NULL;
        }
        arr = resized;
    }

    return arr;
}

/* --- get_samples_required() -> int --- */
static PyObject* RealTimeStretcher_get_samples_required(RealTimeStretcherObject* self, PyObject* Py_UNUSED(ignored)) {
    size_t n = self->stretcher->getSamplesRequired();
    return PyLong_FromSize_t(n);
}

/* --- get_preferred_start_pad() -> int --- */
static PyObject* RealTimeStretcher_get_preferred_start_pad(RealTimeStretcherObject* self, PyObject* Py_UNUSED(ignored)) {
    size_t n = self->stretcher->getPreferredStartPad();
    return PyLong_FromSize_t(n);
}

/* --- get_start_delay() -> int --- */
static PyObject* RealTimeStretcher_get_start_delay(RealTimeStretcherObject* self, PyObject* Py_UNUSED(ignored)) {
    size_t n = self->stretcher->getStartDelay();
    return PyLong_FromSize_t(n);
}

/* --- set_time_ratio(ratio) --- */
static PyObject* RealTimeStretcher_set_time_ratio(RealTimeStretcherObject* self, PyObject* args) {
    double ratio;
    if (!PyArg_ParseTuple(args, "d", &ratio)) {
        return NULL;
    }
    self->stretcher->setTimeRatio(ratio);
    Py_RETURN_NONE;
}

/* --- set_pitch_scale(scale) --- */
static PyObject* RealTimeStretcher_set_pitch_scale(RealTimeStretcherObject* self, PyObject* args) {
    double scale;
    if (!PyArg_ParseTuple(args, "d", &scale)) {
        return NULL;
    }
    self->stretcher->setPitchScale(scale);
    Py_RETURN_NONE;
}

/* --- get_time_ratio() -> float --- */
static PyObject* RealTimeStretcher_get_time_ratio(RealTimeStretcherObject* self, PyObject* Py_UNUSED(ignored)) {
    return PyFloat_FromDouble(self->stretcher->getTimeRatio());
}

/* --- get_pitch_scale() -> float --- */
static PyObject* RealTimeStretcher_get_pitch_scale(RealTimeStretcherObject* self, PyObject* Py_UNUSED(ignored)) {
    return PyFloat_FromDouble(self->stretcher->getPitchScale());
}

/* --- reset() --- */
static PyObject* RealTimeStretcher_reset(RealTimeStretcherObject* self, PyObject* Py_UNUSED(ignored)) {
    self->stretcher->reset();
    Py_RETURN_NONE;
}

static PyMethodDef RealTimeStretcher_methods[] = {
    {"process", (PyCFunction)RealTimeStretcher_process, METH_VARARGS | METH_KEYWORDS,
     "Feed input samples. input: float32 numpy array. final: True on last chunk."},
    {"available", (PyCFunction)RealTimeStretcher_available, METH_NOARGS,
     "Return number of output samples ready. -1 when finished."},
    {"retrieve", (PyCFunction)RealTimeStretcher_retrieve, METH_VARARGS,
     "Retrieve up to count output samples. Returns float32 numpy array."},
    {"get_samples_required", (PyCFunction)RealTimeStretcher_get_samples_required, METH_NOARGS,
     "Samples needed at input before more output available."},
    {"get_preferred_start_pad", (PyCFunction)RealTimeStretcher_get_preferred_start_pad, METH_NOARGS,
     "Silent samples to feed at start for alignment."},
    {"get_start_delay", (PyCFunction)RealTimeStretcher_get_start_delay, METH_NOARGS,
     "Output samples to discard at start for alignment."},
    {"set_time_ratio", (PyCFunction)RealTimeStretcher_set_time_ratio, METH_VARARGS,
     "Set time stretch ratio (output/input duration)."},
    {"set_pitch_scale", (PyCFunction)RealTimeStretcher_set_pitch_scale, METH_VARARGS,
     "Set pitch shift ratio."},
    {"get_time_ratio", (PyCFunction)RealTimeStretcher_get_time_ratio, METH_NOARGS,
     "Get current time ratio."},
    {"get_pitch_scale", (PyCFunction)RealTimeStretcher_get_pitch_scale, METH_NOARGS,
     "Get current pitch scale."},
    {"reset", (PyCFunction)RealTimeStretcher_reset, METH_NOARGS,
     "Reset buffers, keep current ratios."},
    {NULL, NULL, 0, NULL}
};

PyTypeObject RealTimeStretcherType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "rubberband.RealTimeStretcher",
    .tp_basicsize = sizeof(RealTimeStretcherObject),
    .tp_dealloc = (destructor)RealTimeStretcher_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Real-time audio time-stretch and pitch-shift (Rubber Band 4.0)",
    .tp_methods = RealTimeStretcher_methods,
    .tp_init = (initproc)RealTimeStretcher_init,
    .tp_new = PyType_GenericNew,
};

int RealTimeStretcher_Init() {
    if (PyType_Ready(&RealTimeStretcherType) < 0) {
        return -1;
    }
    return 0;
}
