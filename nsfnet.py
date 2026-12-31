#nsfnet.py
from mininet.topo import Topo
from mininet.link import TCLink

class nsfnet(Topo):
    def build(self):
        switches = []
        for i in range(1, 15):
            s = self.addSwitch(
                f's{i}',
                dpid=f'{i:016x}',
                stp=False,
                failMode='secure'
            )
            h = self.addHost(
                f'h{i}',
                ip=f'192.168.1.{i}/24',
                mac=f'00:00:00:00:00:{i:02x}'
            )
            self.addLink(
                h, s, cls=TCLink,
                bw=50, use_htb=True
            )
            switches.append(s)

        links = [
            # (src, dst, bw_Mbps, delay)
            (0,  1,  10, '10ms'),  # s1-s2
            (0,  2,  15, '8ms'),   # s1-s3
            (0,  3,  20, '5ms'),   # s1-s4
            (1,  2,  10, '10ms'),  # s2-s3
            (1,  7,  15, '8ms'),   # s2-s8
            (2,  5,  20, '5ms'),   # s3-s6
            (3,  4,  10, '10ms'),  # s4-s5
            (3,  8,  15, '8ms'),   # s4-s9
            (4,  5,  20, '5ms'),   # s5-s6
            (4,  6,  10, '10ms'),  # s5-s7
            (5,  12, 15, '8ms'),   # s6-s13
            (5,  13, 20, '5ms'),   # s6-s14
            (6,  7,  10, '10ms'),  # s7-s8
            (7,  10, 15, '8ms'),   # s8-s11
            (8,  9,  20, '5ms'),   # s9-s10
            (8,  11, 10, '10ms'),  # s9-s12
            (9,  10, 15, '8ms'),   # s10-s11
            (9,  12, 20, '5ms'),   # s10-s13
            (10, 11, 10, '10ms'),  # s11-s12
            (10, 13, 15, '8ms'),   # s11-s14
            (11, 12, 20, '5ms'),   # s12-s13
        ]

        for src, dst, bw, delay in links:
            self.addLink(
                switches[src], switches[dst],
                cls=TCLink, bw=bw,
                delay=delay, use_htb=True
            )

topos = {'nsfnet': (lambda: nsfnet())}

# ✅ capacity map mirrors links above exactly
LINK_CAPACITY_MAP = {}
_links = [
    (0,  1,  10), (0,  2,  15), (0,  3,  20),
    (1,  2,  10), (1,  7,  15), (2,  5,  20),
    (3,  4,  10), (3,  8,  15), (4,  5,  20),
    (4,  6,  10), (5,  12, 15), (5,  13, 20),
    (6,  7,  10), (7,  10, 15), (8,  9,  20),
    (8,  11, 10), (9,  10, 15), (9,  12, 20),
    (10, 11, 10), (10, 13, 15), (11, 12, 20),
]
for src, dst, bw in _links:
    src_dpid = f'of:{(src+1):016x}'
    dst_dpid = f'of:{(dst+1):016x}'
    LINK_CAPACITY_MAP[(src_dpid, dst_dpid)] = bw
    LINK_CAPACITY_MAP[(dst_dpid, src_dpid)] = bw
