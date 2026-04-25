#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <iostream>
#include <vector>

namespace py = pybind11;


void softmax_regression_epoch_cpp(const float *X, const unsigned char *y,
								  float *theta, size_t m, size_t n, size_t k,
								  float lr, size_t batch)
{
    /**
     * A C++ version of the softmax regression epoch code.  This should run a
     * single epoch over the data defined by X and y (and sizes m,n,k), and
     * modify theta in place.  Your function will probably want to allocate
     * (and then delete) some helper arrays to store the logits and gradients.
     *
     * Args:
     *     X (const float *): pointer to X data, of size m*n, stored in row
     *          major (C) format
     *     y (const unsigned char *): pointer to y data, of size m
     *     theta (float *): pointer to theta data, of size n*k, stored in row
     *          major (C) format
     *     m (size_t): number of examples
     *     n (size_t): input dimension
     *     k (size_t): number of classes
     *     lr (float): learning rate / SGD step size
     *     batch (int): SGD minibatch size
     *
     * Returns:
     *     (None)
     */

    /// BEGIN YOUR CODE
    if (batch == 0) {
        return;
    }

    for (size_t start = 0; start < m; start += batch) {
        const size_t batch_size = (start + batch <= m) ? batch : (m - start);
        std::vector<float> probs(batch_size * k, 0.0f);

        for (size_t i = 0; i < batch_size; ++i) {
            const float *x_row = X + (start + i) * n;
            float *prob_row = probs.data() + i * k;
            float exp_sum = 0.0f;

            for (size_t cls = 0; cls < k; ++cls) {
                float logit = 0.0f;
                for (size_t feat = 0; feat < n; ++feat) {
                    logit += x_row[feat] * theta[feat * k + cls];
                }
                prob_row[cls] = std::exp(logit);
                exp_sum += prob_row[cls];
            }

            for (size_t cls = 0; cls < k; ++cls) {
                prob_row[cls] /= exp_sum;
            }
            prob_row[y[start + i]] -= 1.0f;
        }

        for (size_t feat = 0; feat < n; ++feat) {
            for (size_t cls = 0; cls < k; ++cls) {
                float grad = 0.0f;
                for (size_t i = 0; i < batch_size; ++i) {
                    grad += X[(start + i) * n + feat] * probs[i * k + cls];
                }
                theta[feat * k + cls] -= lr * grad / batch_size;
            }
        }
    }
    /// END YOUR CODE
}


/**
 * This is the pybind11 code that wraps the function above.  It's only role is
 * wrap the function above in a Python module, and you do not need to make any
 * edits to the code
 */
PYBIND11_MODULE(simple_ml_ext, m) {
    m.def("softmax_regression_epoch_cpp",
    	[](py::array_t<float, py::array::c_style> X,
           py::array_t<unsigned char, py::array::c_style> y,
           py::array_t<float, py::array::c_style> theta,
           float lr,
           int batch) {
        softmax_regression_epoch_cpp(
        	static_cast<const float*>(X.request().ptr),
            static_cast<const unsigned char*>(y.request().ptr),
            static_cast<float*>(theta.request().ptr),
            X.request().shape[0],
            X.request().shape[1],
            theta.request().shape[1],
            lr,
            batch
           );
    },
    py::arg("X"), py::arg("y"), py::arg("theta"),
    py::arg("lr"), py::arg("batch"));
}
