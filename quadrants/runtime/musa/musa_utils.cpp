#include "quadrants/runtime/musa/musa_utils.h"
#include "quadrants/rhi/musa/musa_context.h"

namespace quadrants::lang {
namespace musa {

bool on_musa_device(void *ptr) {
  unsigned int attr_val = 0;
  uint32_t ret_code =
      MUSADriver::get_instance().mem_get_attribute.call(&attr_val, MU_POINTER_ATTRIBUTE_MEMORY_TYPE, (void *)ptr);
  return ret_code == MU_SUCCESS && attr_val == MU_MEMORYTYPE_DEVICE;
}

}  // namespace musa
}  // namespace quadrants::lang
