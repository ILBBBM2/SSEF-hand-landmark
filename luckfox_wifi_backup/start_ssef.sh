#!/bin/sh
ACTION="${1:-start}"

stop_all() {
    if [ -f /tmp/ssef_ap_guard.pid ]; then
        gpid="$(cat /tmp/ssef_ap_guard.pid 2>/dev/null)"
        [ -n "$gpid" ] && kill -9 "$gpid" 2>/dev/null
        rm -f /tmp/ssef_ap_guard.pid
    fi
    killall -9 wpa_supplicant hostapd dnsmasq udhcpc udhcpd rkipc rkaiq_3A_server ssef_edge_cam 2>/dev/null
    sleep 1
}

if [ "$ACTION" = "stop" ]; then
    stop_all
    exit 0
fi

amixer cset name='DAC LINEOUT Volume' 28 >/dev/null 2>&1
[ -f /etc/profile.d/RkEnv.sh ] && . /etc/profile.d/RkEnv.sh
export LD_LIBRARY_PATH="/oem/usr/lib:/usr/lib:${LD_LIBRARY_PATH}"

stop_all

if [ ! -d /sys/class/net/wlan0 ]; then
    (cd /oem/usr/ko && sh insmod_ko.sh)
    for i in 1 2 3 4 5 6 7 8 9 10; do
        [ -d /sys/class/net/wlan0 ] && break
        sleep 1
    done
fi

if [ -x /oem/usr/bin/rkipc ]; then
    /oem/usr/bin/rkipc -a /oem/usr/share/iqfiles >/dev/null 2>&1 &
    sleep 5
fi

# Clear wpa_supplicant (spawned during init) and any udhcpc from S99hciinit
killall -9 wpa_supplicant udhcpc udhcpd 2>/dev/null
sleep 1

rfkill unblock all 2>/dev/null
ip link set wlan0 down
iw dev wlan0 set type __ap 2>/dev/null
sleep 1

cat << 'HCONF' > /tmp/hostapd_ssef.conf
interface=wlan0
driver=nl80211
ssid=SSEF-Glasses
hw_mode=g
channel=6
wmm_enabled=0
auth_algs=1
wpa=2
wpa_passphrase=ssef2027
wpa_key_mgmt=WPA-PSK
rsn_pairwise=CCMP
HCONF

cat << 'DCONF' > /etc/dnsmasq_ssef.conf
user=root
interface=wlan0
bind-interfaces
listen-address=192.168.4.1
no-resolv
no-hosts
dhcp-authoritative
dhcp-range=192.168.4.10,192.168.4.50,255.255.255.0,12h
dhcp-option=3,192.168.4.1
dhcp-option=6,192.168.4.1
dhcp-leasefile=/tmp/dnsmasq.leases
log-dhcp
log-facility=/tmp/dnsmasq_events.log
DCONF

hostapd -B /tmp/hostapd_ssef.conf > /tmp/hostapd.log 2>&1
sleep 2

ip addr flush dev wlan0 2>/dev/null
ip addr add 192.168.4.1/24 dev wlan0
ip link set wlan0 up

rm -f /tmp/dnsmasq.leases /tmp/dnsmasq_events.log /tmp/ssef_ap_guard.log
dnsmasq -C /etc/dnsmasq_ssef.conf > /tmp/dnsmasq.log 2>&1

# Guard wlan0 IPv4 against post-boot rkipc flushes (ifconfig wlan0 0.0.0.0 / ip addr flush)
(
    trap '' HUP
    c=0
    while true; do
        if ! ip addr show wlan0 2>/dev/null | grep -q "inet 192\.168\.4\.1/24"; then
            ip addr add 192.168.4.1/24 dev wlan0 2>/dev/null
            ip link set wlan0 up 2>/dev/null
            if [ "$c" -lt 50 ]; then
                c=$((c + 1))
                echo "$(date): restored 192.168.4.1/24 on wlan0 (#$c)" >> /tmp/ssef_ap_guard.log
            fi
        fi
        sleep 2
    done
) </dev/null >/dev/null 2>&1 &
echo $! > /tmp/ssef_ap_guard.pid

amixer cset name='DAC LINEOUT Volume' 28 >/dev/null 2>&1
chmod +x /userdata/ssef_edge_cam
/userdata/ssef_edge_cam </dev/null >/tmp/ssef_edge_cam.log 2>&1 &
