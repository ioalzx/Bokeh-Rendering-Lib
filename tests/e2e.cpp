#include "bokeh_utils.h"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <array>
#include <iostream>
#include <string_view>

double mean_absolute_error(const cv::Mat& first, const cv::Mat& second) {
    return cv::norm(first, second, cv::NORM_L1) / (first.total() * first.channels());
}

bool check_small_inputs() {
    const cv::Mat parent(3, 22, CV_8UC3, cv::Scalar(33, 77, 155));
    const cv::Mat depthParent(3, 22, CV_8U, cv::Scalar(0));
    const auto source = parent(cv::Rect(1, 1, 20, 1));
    const auto depth = depthParent(cv::Rect(1, 1, 20, 1));
    cv::Mat kernel = cv::Mat::zeros(5, 5, CV_8U);
    kernel.at<uchar>(0, 0) = 255;

    BokehOptions options;
    options.blurStrength = 1;
    options.multiband = false;
    const auto blurred = render_bokeh(source, depth, kernel, options);
    if (blurred.size() != source.size() || mean_absolute_error(source, blurred) != 0) {
        std::cerr << "Uniform one-row image changed across its boundaries\n";
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc == 4 && std::string_view(argv[1]) == "--compare") {
        const auto baseline = cv::imread(argv[2], cv::IMREAD_COLOR);
        const auto optimized = cv::imread(argv[3], cv::IMREAD_COLOR);
        if (baseline.empty() || optimized.empty() || baseline.size() != optimized.size()) {
            return 1;
        }
        const double error = mean_absolute_error(baseline, optimized);
        std::cout << "Baseline comparison, mean absolute BGR difference: " << error << "\n";
        return error < 1 ? 0 : 1;
    }
    if (argc != 5) {
        return 1;
    }
    std::array<cv::Mat, 4> images;
    for (std::size_t i = 0; i < images.size(); ++i) {
        images[i] = cv::imread(argv[i + 1], cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (images[i].empty() || images[i].size() != images[0].size()) {
            std::cerr << "Empty or incorrectly sized image: " << argv[i + 1] << '\n';
            return 1;
        }
    }

    const double first = mean_absolute_error(images[0], images[1]);
    const double second = mean_absolute_error(images[0], images[2]);
    const double between = mean_absolute_error(images[1], images[2]);
    const double sharp = mean_absolute_error(images[0], images[3]);
    std::cout << "Output " << images[0].cols << 'x' << images[0].rows
              << ", mean absolute BGR differences from source: " << first << ", " << second
              << ", between kernels: " << between << ", zero blur: " << sharp << '\n';
    for (int i = 1; i <= 2; ++i) {
        cv::Scalar mean, deviation;
        cv::meanStdDev(images[i], mean, deviation);
        if (*std::min_element(deviation.val, deviation.val + 3) < 10) {
            std::cerr << "Rendered image lacks variation\n";
            return 1;
        }
    }
    return first > 1 && first < 30 && second > 1 && second < 30 &&
        between > 0.1 && sharp == 0 && check_small_inputs() ? 0 : 1;
}
