#include "Tracking.h"

#include <iostream>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>

Tracking::Tracking(Visualizer* visualizer, const cv::Mat& K, float baseline)
    : visualizer_(visualizer),
      K_(K),
      baseline_(baseline),
      is_initialized_(false) {}

Sophus::SE3f Tracking::run(const cv::Mat& img_left,
                           const cv::Mat& img_right,
                           double timestamp) {
    // 이미지 유효성 검사
    if (img_left.empty() || img_right.empty()) {
        std::cerr << "경고: 빈 이미지가 입력됨" << std::endl;
        return last_frame_.getPose();
    }

    if (img_left.size() != img_right.size()) {
        std::cerr << "경고: 좌우 이미지 크기 불일치" << std::endl;
        return last_frame_.getPose();
    }

    current_frame_ = Frame(img_left, img_right, timestamp);

    // 특징점 추출
    current_frame_.extractFeatures();

    // 스테레오 매칭
    current_frame_.computeStereoMatches();

    // 3D 포인트 계산
    current_frame_.compute3DPoints(K_, baseline_);

    // 포즈 추정
    if (!is_initialized_) {
        // 첫 프레임: Identity 포즈로 초기화
        current_frame_.setPose(Sophus::SE3f());
        is_initialized_ = true;
    } else {
        bool success = current_frame_.estimatePosePnP(last_frame_, K_);

        if (success) {
            Sophus::SE3f world_pose = current_frame_.getPose();
            current_frame_.setPose(world_pose);
        } else {
            std::cout << "PnP failed, using last pose" << std::endl;
            current_frame_.setPose(last_frame_.getPose());
        }
    }

    // 시각화 업데이트
    if (visualizer_) {
        visualizer_->updatePose(current_frame_.getPose());
        visualizer_->updateImages(img_left, img_right);
        visualizer_->updatePoints(current_frame_.points_3d_,
                                  current_frame_.getPose());
        visualizer_->updateStereoMatches(current_frame_.keypoints_left_,
                                         current_frame_.keypoints_right_,
                                         current_frame_.stereo_matches_);
    }

    // 현재 프레임을 다음 반복을 위해 저장
    last_frame_ = current_frame_;

    return current_frame_.getPose();
}
