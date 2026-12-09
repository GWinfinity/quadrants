#include "quadrants/platform/musa/detect_musa.h"

#include <iostream>

#if defined(QD_WITH_MUSA)
#include "quadrants/rhi/musa/musa_driver.h"
#endif

namespace quadrants {

bool is_musa_api_available() {
#if defined(QD_WITH_MUSA)
  try {
    auto &instance = lang::MUSADriver::get_instance_without_context();
    return instance.detected();
  } catch (const std::exception &e) {
    std::cerr << "Error occurred while checking MUSA availability: " << e.what() << std::endl;
    return false;
  } catch (...) {
    std::cerr << "Unknown error occurred while checking MUSA availability." << std::endl;
    return false;
  }
#else
  return false;
#endif
}

}  // namespace quadrants
