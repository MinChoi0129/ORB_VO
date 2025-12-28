#pragma once
#include "Frame.h"

class Optimizer {
   public:
    static void bundleAdjustment(const std::vector<Frame>& keyframes);
};