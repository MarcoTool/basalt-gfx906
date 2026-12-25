// src/models/deepseek41/vision/encoder_stub.cpp (HIP port) - the DeepSeek-V4.1 vision encoder is not ported to gfx906.
// Replaces encoder.cu: every entry fails with a clear message, so the model loads and serves text; an image request
// gets the error from init().
#include "basalt/models/deepseek41/vision.hpp"

namespace basalt::models::deepseek41 {

struct VisionBlas::Impl {};
struct VisionEncoder::Impl {};

VisionBlas::VisionBlas() : impl_(new Impl) {}
VisionBlas::~VisionBlas() = default;
bool VisionBlas::open(std::string& err) {
    err = "deepseek41 vision: not ported to gfx906 yet";
    return false;
}

VisionEncoder::VisionEncoder() : impl_(new Impl) {}
VisionEncoder::~VisionEncoder() = default;
int VisionEncoder::width() const { return 0; }
bool VisionEncoder::init(const basalt::vision::Mmproj&, VisionBlas&, std::string& err) {
    err = "deepseek41 vision encoder: not ported to gfx906 yet";
    return false;
}
bool VisionEncoder::reserve(const VisionPlan&, std::string& err) {
    err = "deepseek41 vision encoder: not ported to gfx906 yet";
    return false;
}
bool VisionEncoder::encode(const std::vector<float>&, const VisionPlan&, std::vector<float>&, std::string& err) {
    err = "deepseek41 vision encoder: not ported to gfx906 yet";
    return false;
}

}  // namespace basalt::models::deepseek41
