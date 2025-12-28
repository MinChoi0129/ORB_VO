#include "Visualizer.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

Visualizer::Visualizer()
    : finish_requested_(false),
      is_finished_(false),
      has_new_image_(false),
      follow_camera_(true),
      show_points_(true),
      handler_3d_(nullptr) {
    current_pose_ = Sophus::SE3f();
}

Visualizer::~Visualizer() {
    requestFinish();
    if (viewer_thread_.joinable()) {
        viewer_thread_.join();
    }
    cv::destroyAllWindows();

    delete handler_3d_;
    handler_3d_ = nullptr;
}

void Visualizer::run() {
    viewer_thread_ = std::thread(&Visualizer::viewerThread, this);
}

void Visualizer::requestFinish() { finish_requested_ = true; }

bool Visualizer::isFinished() const { return is_finished_; }

void Visualizer::updatePose(const Sophus::SE3f& pose) {
    std::lock_guard<std::mutex> lock(pose_mutex_);
    current_pose_ = pose;
    trajectory_.push_back(pose);
}

void Visualizer::updateImages(const cv::Mat& img_left,
                              const cv::Mat& img_right) {
    std::lock_guard<std::mutex> lock(image_mutex_);
    image_left_ = img_left.clone();
    image_right_ = img_right.clone();
    has_new_image_ = true;
}

void Visualizer::updatePoints(const std::vector<cv::Point3f>& points,
                              const Sophus::SE3f& pose) {
    std::lock_guard<std::mutex> lock(points_mutex_);

    // 카메라 좌표계 -> 월드 좌표계 변환
    Eigen::Matrix3f R = pose.rotationMatrix();
    Eigen::Vector3f t = pose.translation();

    for (const auto& pt : points) {
        if (pt.z > 0) {
            Eigen::Vector3f p_cam(pt.x, pt.y, pt.z);
            Eigen::Vector3f p_world = R * p_cam + t;
            world_points_.push_back(p_world);
        }
    }
}

void Visualizer::updateStereoMatches(
    const std::vector<cv::KeyPoint>& keypoints_left,
    const std::vector<cv::KeyPoint>& keypoints_right,
    const std::vector<cv::DMatch>& matches) {
    std::lock_guard<std::mutex> lock(image_mutex_);
    keypoints_left_ = keypoints_left;
    keypoints_right_ = keypoints_right;
    stereo_matches_ = matches;
}

void Visualizer::initializePangolin(pangolin::OpenGlRenderState& s_cam) {
    // Pangolin 윈도우 생성
    pangolin::CreateWindowAndBind("ORB Stereo VO - 3D Viewer",
                                  WINDOW_WIDTH,
                                  WINDOW_HEIGHT);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    // 카메라 설정
    s_cam = pangolin::OpenGlRenderState(
        pangolin::ProjectionMatrix(WINDOW_WIDTH,
                                   WINDOW_HEIGHT,
                                   500,
                                   500,
                                   512,
                                   389,
                                   0.1,
                                   1000),
        pangolin::ModelViewLookAt(0, -10, -20, 0, 0, 0, pangolin::AxisNegY));

    glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
}

void Visualizer::drawWorldAxes() {
    glLineWidth(3.0f);
    glBegin(GL_LINES);
    glColor3f(1.0f, 0.0f, 0.0f);  // X축: 빨강
    glVertex3f(0, 0, 0);
    glVertex3f(1, 0, 0);
    glColor3f(0.0f, 1.0f, 0.0f);  // Y축: 초록
    glVertex3f(0, 0, 0);
    glVertex3f(0, 1, 0);
    glColor3f(0.0f, 0.0f, 1.0f);  // Z축: 파랑
    glVertex3f(0, 0, 0);
    glVertex3f(0, 0, 1);
    glEnd();
}

void Visualizer::viewerThread() {
    pangolin::OpenGlRenderState s_cam;
    initializePangolin(s_cam);

    // UI 패널 생성
    pangolin::CreatePanel("ui").SetBounds(0.0,
                                          1.0,
                                          0.0,
                                          pangolin::Attach::Pix(180));

    pangolin::Var<bool> ui_follow_camera("ui.Follow Camera", true, true);
    pangolin::Var<bool> ui_show_points("ui.Show Points", true, true);
    pangolin::Var<bool> ui_reset_view("ui.Reset View", false, false);

    // 인터랙티브 뷰 생성
    handler_3d_ = new pangolin::Handler3D(s_cam);
    pangolin::View& d_cam =
        pangolin::CreateDisplay()
            .SetBounds(0.0, 1.0, pangolin::Attach::Pix(180), 1.0)
            .SetHandler(handler_3d_);

    while (!pangolin::ShouldQuit() && !finish_requested_) {
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        // UI 상태 업데이트
        follow_camera_ = ui_follow_camera;
        show_points_ = ui_show_points;

        if (pangolin::Pushed(ui_reset_view)) {
            s_cam.SetModelViewMatrix(
                pangolin::ModelViewLookAt(0,
                                          -10,
                                          -20,
                                          0,
                                          0,
                                          0,
                                          pangolin::AxisNegY));
        }

        // 현재 카메라 포즈 가져오기
        Sophus::SE3f current_pose;
        {
            std::lock_guard<std::mutex> lock(pose_mutex_);
            current_pose = current_pose_;
        }

        // Follow Camera 모드
        if (follow_camera_) {
            Eigen::Vector3f cam_pos = current_pose.translation();
            Eigen::Matrix3f R = current_pose.rotationMatrix();
            Eigen::Vector3f forward = R.col(2);
            Eigen::Vector3f up = -R.col(1);

            Eigen::Vector3f eye = cam_pos - forward * FOLLOW_CAMERA_DISTANCE +
                                  up * FOLLOW_CAMERA_HEIGHT;
            s_cam.SetModelViewMatrix(pangolin::ModelViewLookAt(eye.x(),
                                                               eye.y(),
                                                               eye.z(),
                                                               cam_pos.x(),
                                                               cam_pos.y(),
                                                               cam_pos.z(),
                                                               up.x(),
                                                               up.y(),
                                                               up.z()));
        }

        d_cam.Activate(s_cam);

        drawWorldAxes();
        drawTrajectory();

        if (show_points_) {
            drawPoints();
        }

        drawCurrentCamera(current_pose);
        showStereoMatchingResult();

        pangolin::FinishFrame();

        std::this_thread::sleep_for(
            std::chrono::milliseconds(VIEWER_THREAD_SLEEP_MS));
    }

    is_finished_ = true;
}

void Visualizer::drawCurrentCamera(const Sophus::SE3f& pose) {
    const float w = CAMERA_SIZE;
    const float h = w * 0.75f;
    const float z = w * 0.6f;

    Eigen::Matrix4f Twc = pose.matrix();

    glPushMatrix();
    glMultMatrixf(Twc.data());

    glLineWidth(CAMERA_LINE_WIDTH);
    glColor3f(0.0f, 1.0f, 0.0f);

    glBegin(GL_LINES);
    // 카메라 프러스텀
    glVertex3f(0, 0, 0);
    glVertex3f(w, h, z);
    glVertex3f(0, 0, 0);
    glVertex3f(w, -h, z);
    glVertex3f(0, 0, 0);
    glVertex3f(-w, -h, z);
    glVertex3f(0, 0, 0);
    glVertex3f(-w, h, z);

    // 앞면 사각형
    glVertex3f(w, h, z);
    glVertex3f(w, -h, z);
    glVertex3f(-w, h, z);
    glVertex3f(-w, -h, z);
    glVertex3f(-w, h, z);
    glVertex3f(w, h, z);
    glVertex3f(-w, -h, z);
    glVertex3f(w, -h, z);
    glEnd();

    glPopMatrix();
}

void Visualizer::drawTrajectory() {
    std::lock_guard<std::mutex> lock(pose_mutex_);

    if (trajectory_.size() < 2) {
        return;
    }

    // 궤적을 빨간색 선으로 연결
    glLineWidth(TRAJECTORY_LINE_WIDTH);
    glColor3f(1.0f, 0.0f, 0.0f);

    glBegin(GL_LINE_STRIP);
    for (size_t i = 0; i < trajectory_.size(); ++i) {
        Eigen::Vector3f pos = trajectory_[i].translation();
        glVertex3f(pos.x(), pos.y(), pos.z());
    }
    glEnd();

    // 과거 위치를 점으로 표시 (그라데이션)
    glPointSize(4.0f);
    glBegin(GL_POINTS);
    for (size_t i = 0; i < trajectory_.size() - 1; ++i) {
        Eigen::Vector3f pos = trajectory_[i].translation();
        float trajectory_progress =
            static_cast<float>(i) / static_cast<float>(trajectory_.size());
        glColor3f(0.5f + 0.5f * trajectory_progress, 0.0f, 0.0f);
        glVertex3f(pos.x(), pos.y(), pos.z());
    }
    glEnd();
}

void Visualizer::drawPoints() {
    std::lock_guard<std::mutex> lock(points_mutex_);

    if (world_points_.empty()) {
        return;
    }

    glPointSize(POINT_SIZE);
    glBegin(GL_POINTS);
    glColor3f(0.5f, 0.5f, 0.5f);

    for (const auto& pt : world_points_) {
        glVertex3f(pt.x(), pt.y(), pt.z());
    }
    glEnd();
}

cv::Mat Visualizer::ensureColorImage(const cv::Mat& image) {
    if (image.channels() == 1) {
        cv::Mat color_image;
        cv::cvtColor(image, color_image, cv::COLOR_GRAY2BGR);
        return color_image;
    }
    return image.clone();
}

void Visualizer::drawStereoMatches(cv::Mat& stereo_view, int offset_x) {
    if (stereo_matches_.empty() || keypoints_left_.empty() ||
        keypoints_right_.empty()) {
        return;
    }

    for (size_t i = 0; i < stereo_matches_.size(); ++i) {
        const cv::DMatch& match = stereo_matches_[i];

        cv::Point2f pt_left = keypoints_left_[match.queryIdx].pt;
        cv::Point2f pt_right = keypoints_right_[match.trainIdx].pt;
        pt_right.x += offset_x;

        // 시차에 따른 색상 (가까우면 빨강, 멀면 파랑)
        float disparity = keypoints_left_[match.queryIdx].pt.x -
                          keypoints_right_[match.trainIdx].pt.x;
        float norm_disp = std::min(disparity / MAX_DISPARITY_FOR_COLOR, 1.0f);

        cv::Scalar color(static_cast<int>(255 * (1.0f - norm_disp)),
                         0,
                         static_cast<int>(255 * norm_disp));

        cv::circle(stereo_view, pt_left, 3, color, -1);
        cv::circle(stereo_view, pt_right, 3, color, -1);

        // 매칭 라인 (일부만 표시)
        if (i % MATCH_LINE_DISPLAY_STEP == 0) {
            cv::line(stereo_view, pt_left, pt_right, color, 1);
        }
    }

    std::string info =
        "Stereo Matches: " + std::to_string(stereo_matches_.size());
    cv::putText(stereo_view,
                info,
                cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX,
                0.7,
                cv::Scalar(0, 255, 0),
                2);
}

void Visualizer::drawEpipolarLines(cv::Mat& stereo_view) {
    for (int y = EPIPOLAR_LINE_SPACING; y < stereo_view.rows;
         y += EPIPOLAR_LINE_SPACING) {
        cv::line(stereo_view,
                 cv::Point(0, y),
                 cv::Point(stereo_view.cols, y),
                 cv::Scalar(0, 50, 0),
                 1);
    }
}

void Visualizer::showStereoMatchingResult() {
    std::lock_guard<std::mutex> lock(image_mutex_);

    if (!has_new_image_ || image_left_.empty() || image_right_.empty()) {
        return;
    }

    // 좌우 이미지를 컬러로 변환
    cv::Mat img_left_color = ensureColorImage(image_left_);
    cv::Mat img_right_color = ensureColorImage(image_right_);

    // 좌우 이미지 결합
    cv::Mat stereo_view;
    cv::hconcat(img_left_color, img_right_color, stereo_view);

    // 스테레오 매칭 결과 시각화
    int offset_x = image_left_.cols;
    drawStereoMatches(stereo_view, offset_x);

    // 에피폴라 라인
    drawEpipolarLines(stereo_view);

    cv::imshow("Stereo Matching Result", stereo_view);
    cv::waitKey(1);

    has_new_image_ = false;
}
