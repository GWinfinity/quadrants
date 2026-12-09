#include "quadrants/runtime/musa/graph_manager.h"

namespace quadrants::lang {
namespace musa {

// No-op: graph capture on MUSA is not yet implemented. The header provides an
// inline stub that always returns false so the launcher falls back to normal
// kernel dispatch.

}  // namespace musa
}  // namespace quadrants::lang
