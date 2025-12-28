#pragma once
#include <opencv2/features2d.hpp>

#include "Frame.h"
#include "Visualizer.h"

class Tracking {
   public:
    Tracking(Visualizer* visualizer, const cv::Mat& K, float baseline);

    Sophus::SE3f run(const cv::Mat& img_left,
                     const cv::Mat& img_right,
                     double timestamp);

   private:
    // 프레임 관련
    Frame current_frame_;
    Frame last_frame_;
    bool is_initialized_;

    // 카메라 파라미터
    cv::Mat K_;
    float baseline_;

    // 시각화
    Visualizer* visualizer_;
};
