// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <string>

#include "Common/HttpRequest.h"
#include "Common/Network.h"
#include "Core/HW/EXI/EXI_Device.h"
#include "Core/HW/GCMemcard/GCMemcard.h"
#include "Core/System.h"

namespace
{
// A server that only counts who comes
class Listener
{
public:
  Listener()
  {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t size = sizeof(address);
    EXPECT_EQ(bind(m_fd, reinterpret_cast<sockaddr*>(&address), size), 0);
    EXPECT_EQ(listen(m_fd, 4), 0);
    EXPECT_EQ(getsockname(m_fd, reinterpret_cast<sockaddr*>(&address), &size), 0);
    m_port = ntohs(address.sin_port);
  }
  ~Listener() { close(m_fd); }
  std::string URL() const { return "http://127.0.0.1:" + std::to_string(m_port) + "/"; }
  bool WasContacted() const
  {
    pollfd p{m_fd, POLLIN, 0};
    return poll(&p, 1, 0) == 1;
  }

private:
  int m_fd = socket(AF_INET, SOCK_STREAM, 0);
  int m_port = 0;
};

class Offline : public testing::Test
{
protected:
  void TearDown() override { Common::SetOffline(false); }
};
}  // namespace

TEST_F(Offline, AnHttpRequestReachesNobody)
{
  for (const bool offline : {false, true})
  {
    Common::SetOffline(offline);
    const Listener listener;
    // The listener never answers, so a request that reached it is given up
    Common::HttpRequest request{std::chrono::milliseconds{300},
                                [&](s64, s64, s64, s64) { return !listener.WasContacted(); }};
    EXPECT_FALSE(request.Get(listener.URL()).has_value());
    EXPECT_EQ(listener.WasContacted(), !offline);
  }
}

TEST_F(Offline, ANetworkAdapterIsNoDevice)
{
  using namespace ExpansionInterface;
  Common::SetOffline(true);
  Memcard::HeaderData unused;
  for (const EXIDeviceType type :
       {EXIDeviceType::Ethernet, EXIDeviceType::EthernetTapServer, EXIDeviceType::EthernetXLink,
        EXIDeviceType::EthernetBuiltIn, EXIDeviceType::EthernetIPC, EXIDeviceType::ModemTapServer,
        EXIDeviceType::Gecko})
  {
    const auto device = EXIDevice_Create(Core::System::GetInstance(), type, 2, unused);
    EXPECT_EQ(device->m_device_type, EXIDeviceType::None);
  }
}
