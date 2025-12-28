#include "Frame.h"

#include <Eigen/Core>
#include <iostream>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

Frame::Frame(const cv::Mat& img_left,
             const cv::Mat& img_right,
             double timestamp)
    : image_left_(img_left), image_right_(img_right), timestamp_(timestamp) {
    pose_ = Sophus::SE3f();
    orb_extractor_ = cv::ORB::create(ORB_NUM_FEATURES);
    bf_matcher_ = cv::BFMatcher(cv::NORM_HAMMING, true);
}

void Frame::extractFeatures() {
    orb_extractor_->detectAndCompute(image_left_,
                                     cv::noArray(),
                                     keypoints_left_,
                                     descriptors_left_);
    orb_extractor_->detectAndCompute(image_right_,
                                     cv::noArray(),
                                     keypoints_right_,
                                     descriptors_right_);
}

void Frame::computeStereoMatches() {
    std::vector<cv::DMatch> initial_matches;
    bf_matcher_.match(descriptors_left_, descriptors_right_, initial_matches);

    // 에피폴라 제약 조건 필터링 (y좌표 차이가 작은 매칭만 유지)
    stereo_matches_.clear();

    for (const auto& match : initial_matches) {
        float y_left = keypoints_left_[match.queryIdx].pt.y;
        float y_right = keypoints_right_[match.trainIdx].pt.y;

        if (std::abs(y_left - y_right) < STEREO_EPIPOLAR_THRESHOLD) {
            stereo_matches_.push_back(match);
        }
    }
}

void Frame::compute3DPoints(const cv::Mat& K, float baseline) {
    // K 행렬 유효성 검사
    if (K.empty() || K.rows != 3 || K.cols != 3) {
        std::cerr << "경고: 유효하지 않은 카메라 행렬" << std::endl;
        return;
    }

    float fx = K.at<float>(0, 0);
    float fy = K.at<float>(1, 1);
    float cx = K.at<float>(0, 2);
    float cy = K.at<float>(1, 2);

    if (fx <= 0 || fy <= 0) {
        std::cerr << "경고: 유효하지 않은 초점 거리" << std::endl;
        return;
    }

    points_3d_.assign(keypoints_left_.size(), cv::Point3f(0, 0, 0));

    for (const auto& match : stereo_matches_) {
        int left_keypoint_idx = match.queryIdx;
        int right_keypoint_idx = match.trainIdx;

        // 인덱스 범위 검사
        if (left_keypoint_idx < 0 ||
            left_keypoint_idx >= static_cast<int>(keypoints_left_.size()) ||
            right_keypoint_idx < 0 ||
            right_keypoint_idx >= static_cast<int>(keypoints_right_.size())) {
            continue;
        }

        float left_pixel_x = keypoints_left_[left_keypoint_idx].pt.x;
        float right_pixel_x = keypoints_right_[right_keypoint_idx].pt.x;
        float left_pixel_y = keypoints_left_[left_keypoint_idx].pt.y;

        float disparity = left_pixel_x - right_pixel_x;

        // 유효한 시차값만 처리
        if (disparity < MINIMUM_DISPARITY) continue;

        float depth = (fx * baseline) / disparity;
        float point_x = (left_pixel_x - cx) * depth / fx;
        float point_y = (left_pixel_y - cy) * depth / fy;

        points_3d_[left_keypoint_idx] = cv::Point3f(point_x, point_y, depth);
    }
}

bool Frame::estimatePosePnP(const Frame& ref_frame, const cv::Mat& K) {
    // 현재 프레임과 참조 프레임 간 디스크립터 매칭
    std::vector<cv::DMatch> inter_matches;
    bf_matcher_.match(descriptors_left_,
                      ref_frame.descriptors_left_,
                      inter_matches);

    // PnP를 위한 3D-2D 대응점 구성
    std::vector<cv::Point3f> object_points;  // 참조 프레임의 3D 좌표
    std::vector<cv::Point2f> image_points;   // 현재 프레임의 2D 픽셀 좌표

    for (const auto& match : inter_matches) {
        int idx_curr = match.queryIdx;
        int idx_ref = match.trainIdx;

        cv::Point3f pt_ref = ref_frame.points_3d_[idx_ref];

        // 유효한 3D 포인트만 사용
        if (pt_ref.z > 0) {
            object_points.push_back(pt_ref);
            image_points.push_back(keypoints_left_[idx_curr].pt);
        }
    }

    // 매칭점이 너무 적으면 추정 실패
    if (object_points.size() < MIN_PNP_MATCHES) {
        std::cerr << "PnP 실패: 유효한 3D-2D 매칭 부족 ("
                  << object_points.size() << "/" << MIN_PNP_MATCHES << " 필요)"
                  << std::endl;
        return false;
    }

    // SolvePnPRansac 실행
    cv::Mat rvec, tvec, inliers;
    bool success = cv::solvePnPRansac(object_points,
                                      image_points,
                                      K,
                                      cv::noArray(),
                                      rvec,
                                      tvec,
                                      false,
                                      RANSAC_MAX_ITERATIONS,
                                      RANSAC_REPROJECTION_ERROR,
                                      RANSAC_CONFIDENCE,
                                      inliers);

    if (!success) {
        std::cerr << "PnP RANSAC 실패: 수렴하지 않음" << std::endl;
        return false;
    }

    // 결과 변환 (OpenCV -> Sophus)
    cv::Mat R_cv;
    cv::Rodrigues(rvec, R_cv);

    Eigen::Matrix3f R_eig;
    Eigen::Vector3f t_eig;

    R_eig << R_cv.at<double>(0, 0), R_cv.at<double>(0, 1),
        R_cv.at<double>(0, 2), R_cv.at<double>(1, 0), R_cv.at<double>(1, 1),
        R_cv.at<double>(1, 2), R_cv.at<double>(2, 0), R_cv.at<double>(2, 1),
        R_cv.at<double>(2, 2);

    t_eig << tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2);

    // pose_current_from_reference: 참조 -> 현재 좌표계 변환
    Sophus::SE3f pose_current_from_reference(R_eig, t_eig);

    // pose_reference_from_current: 현재가 참조로부터 얼마나 움직였는지
    Sophus::SE3f pose_reference_from_current =
        pose_current_from_reference.inverse();

    // 월드 기준 현재 포즈 계산
    pose_ = ref_frame.pose_ * pose_reference_from_current;

    return true;
}

void Frame::setPose(const Sophus::SE3f& pose) { pose_ = pose; }

Sophus::SE3f Frame::getPose() const { return pose_; }
