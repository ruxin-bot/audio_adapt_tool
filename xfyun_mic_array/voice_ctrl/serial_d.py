import serial #导入模块
import json
import time
import os

woshuo = b'\xa5\x01\x01\x04\x00\x00\x00\xa5\x00\x00\x00\xb0'
queren = b'\xA5\x01\xff\x04\x00\x00\x00\xA5\x00\x00\x00\xB2'

len_r = 0
data_list = []
buf = []
buf_flag = 0
first = 0

def deal_file():
    if os.path.getsize('./file.txt') == 0:
        f = open("./file.txt",mode = 'w+')
        f.write("text!")
        f.close()
        #print("写入成功")
        
    #else :
        #print("不必写入了")


def deal(data_list):
    global first
    str1 = str(data_list)

    f_data = str1.find('{') #从左侧开始找
    l_data = str1.rfind('}') #从右侧开始找
    str1 = str1[f_data:l_data+1]

    str1 = str1.replace("\\","")
    str1 = str1.replace("', b'","")
    str1 = str1.replace('"{',"{")
    str1 = str1.replace('}"',"}")
    #str1 = str1.replace("{",'"{')
    #str1 = str1.replace("}",'}"')

    
    #print(str1)
    json_str = json.loads(str1)
    print("-**-"*20)
    #print(json_str)
    #print(type(json_str))
    if 'code' in json_str and first == 0:
        sss = json_str['content']
        print(json_str['content'])   
        first = 1
    else:
        angle =str(json_str['content']['info']['ivw']['angle'])
        print("你说的话是："+json_str['content']['result']) #获取语音唤醒的结果
        print("唤醒的角度为：",angle) 
        deal_file()

try:
    # 打开串口，并得到串口对象  
    # /dev/ttyUSB0    jetson nano    pi
    # COM3
    ser=serial.Serial("/dev/ttyUSB0", 115200, 8,'N',1,timeout = 5)
    print("打开串口 ")

    while(1):
        rcv = ser.read_all()
        len_r = len(rcv)
        if rcv == woshuo:
            ser.write(queren)
            print("#####")
            
        elif(len_r > 1) :
            buf.append(rcv)
            buf_flag = 1
            #print(rcv)
            #print("----"*10)

        elif len_r < 1 and buf_flag==1:
            buf_flag = 0
            data_list = buf
            buf = []
            #print(data_list)
            #print("-**-"*20)
            deal(data_list)

        time.sleep(0.5) #增加适当的延迟即可

    ser.close()#关闭串口

except Exception as e:
    print("---异常---：",e)
    print("温馨提示：请把阵列断电再运行该程序")



