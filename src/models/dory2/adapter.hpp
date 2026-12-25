#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::dory2 {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::dory2
