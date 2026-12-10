#pragma once

#include <opencv2/core.hpp>

#include <string>

struct BokehOptions {
    double focus = 0.4;
    double blurStrength = 0.03;
    double aperture = 1.0;
    int levels = 8;
    double highlightPower = 3.0;
    bool multiband = true;
};

// Inputs are CV_8UC3 BGR, CV_8UC1 depth (white is near), and a CV_8UC1 aperture image.
cv::Mat render_bokeh(const cv::Mat& source, const cv::Mat& depth, const cv::Mat& kernel,
                     const BokehOptions& options = {});

cv::Mat create_circular_mask(int size, double radius = 0);
extern "C" double compute_dof(double f_depth, double weight = 1);
extern "C" double compute_coc(double o_depth, double f_depth, double dof, double weight = 0.1);

// Legacy CPU ABI: tightly packed double BGR and depth in [0,255].
// Returns tightly packed byte BGR, or nullptr on error. Free it with release().
extern "C" uchar* bokeh_rendering_approx_h(
    int rows, int cols, uchar* img_src_p, uchar* depth_map_src_p, double f_depth,
    double weight_coc = 0.05, double weight_dof = 1, const char* kernel_path = "",
    int level = 12, double bokeh_level = 3, bool lap_b = true);
extern "C" void release(uchar* data);

cv::Mat bokeh_rendering(std::string input_path, std::string depth_map_path,
                        double f_depth, double weight_coc = 0.05,
                        double weight_dof = 1, const std::string& kernel_path = "");
