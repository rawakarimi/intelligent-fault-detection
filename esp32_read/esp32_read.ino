#include <Wire.h>
#include <Adafruit_INA219.h>
#include <OneWire.h>
#include <DallasTemperature.h>

#define X_PIN 4
#define Y_PIN 5
#define Z_PIN 6
#define MIC_PIN 7
#define ONE_WIRE_BUS 1

Adafruit_INA219 ina219;
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature sensors(&oneWire);

const int windowSize = 100;

float offsetX=0, offsetY=0, offsetZ=0;
float bx[windowSize], by[windowSize], bz[windowSize];
float micBuffer[windowSize];

int idx=0;

unsigned long lastPrint=0;
const unsigned long printInterval=100;

void calibrateAccel() {

  long sx=0, sy=0, sz=0;

  for(int i=0;i<500;i++){
    sx+=analogRead(X_PIN);
    sy+=analogRead(Y_PIN);
    sz+=analogRead(Z_PIN);
    delay(2);
  }

  offsetX=sx/500.0;
  offsetY=sy/500.0;
  offsetZ=sz/500.0;
}

float rms(float *b,int n){
  float s=0;
  for(int i=0;i<n;i++){
    s+=b[i]*b[i];
  }
  return sqrt(s/n);
}

void setup(){

  Serial.begin(115200);

  Wire.begin(8,9);

  ina219.begin();
  ina219.setCalibration_32V_2A();

  sensors.begin();

  delay(150);

  calibrateAccel();

  // CSV Header
  Serial.println("time,ax_rms,ay_rms,az_rms,mic,temp,current_mA,voltage");
}

void loop(){

  float x=analogRead(X_PIN)-offsetX;
  float y=analogRead(Y_PIN)-offsetY;
  float z=analogRead(Z_PIN)-offsetZ;
  float mic=analogRead(MIC_PIN);

  bx[idx]=x;
  by[idx]=y;
  bz[idx]=z;
  micBuffer[idx]=mic;

  idx++;

  if(idx>=windowSize){

    float rx=rms(bx,windowSize);
    float ry=rms(by,windowSize);
    float rz=rms(bz,windowSize);
    float micLevel=rms(micBuffer,windowSize);

    unsigned long now=millis();

    if(now-lastPrint>=printInterval){

      sensors.requestTemperatures();
      float temp=sensors.getTempCByIndex(0);

      float current=ina219.getCurrent_mA();
      float voltage=ina219.getBusVoltage_V();

      // CSV DATA OUTPUT
      Serial.print(now);
      Serial.print(",");
      Serial.print(rx);
      Serial.print(",");
      Serial.print(ry);
      Serial.print(",");
      Serial.print(rz);
      Serial.print(",");
      Serial.print(micLevel);
      Serial.print(",");
      Serial.print(temp);
      Serial.print(",");
      Serial.print(current);
      Serial.print(",");
      Serial.println(voltage);

      lastPrint=now;
    }

    idx=0;
  }

  delay(2);
}