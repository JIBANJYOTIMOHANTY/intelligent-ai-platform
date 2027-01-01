import { ComponentFixture, TestBed } from '@angular/core/testing';

import { ModelInformation } from './model-information';

describe('ModelInformation', () => {
  let component: ModelInformation;
  let fixture: ComponentFixture<ModelInformation>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ModelInformation],
    }).compileComponents();

    fixture = TestBed.createComponent(ModelInformation);
    component = fixture.componentInstance;
    await fixture.whenStable();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });
});
